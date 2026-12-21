/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * FP32 attention and per-sequence state for the standalone Small probe. */
#include "../host/inkling2_small_handoff.h"
#include "inkling2_small_cuda_post.cuh"
#include "kernels.hpp"
#ifdef IFN_SMALL_SHARED_QKV
#include "inkling2_small_qkv.cuh"
#endif
#ifdef IFN_SMALL_WIDE_DENSE
#include "kernels_common.cuh"
#endif

#include <cmath>
#include <initializer_list>
#include <new>

#ifdef IFN_SMALL_ATTENTION_TILE
extern "C" int ifn_small_cuda_attention_tile(void) { return IFN_SMALL_ATTENTION_ROWS; }
#endif

#if defined(IFN_SMALL_DECODE_PRODUCTS) && (!defined(IFN_SMALL_DECODE_TILE) || !defined(IFN_SMALL_VALUE_HEADS))
#error "Single-query products require tiled decode with normalized scores"
#endif
#if defined(IFN_SMALL_VALUE_LOOKAHEAD) && !defined(IFN_SMALL_DECODE_PRODUCTS)
#error "Value lookahead requires staged single-query attention"
#endif
#if defined(IFN_SMALL_DECODE_CLIP) && !defined(IFN_SMALL_DECODE_PRODUCTS)
#error "Decode clip requires staged single-query attention"
#endif
#if defined(IFN_SMALL_PAIR_VALUES) && !defined(IFN_SMALL_PAIR_TILE)
#error "Concurrent values require independent paired attention tiles"
#endif
#ifdef IFN_SMALL_PAIR_TILE
#ifndef IFN_SMALL_DECODE_PRODUCTS
#error "Pair tiles require the qualified single-query product path"
#endif
#ifdef IFN_SMALL_PAIR_VALUES
extern "C" int ifn_small_cuda_pair_tile_version(void) { return 2; }
#else
extern "C" int ifn_small_cuda_pair_tile_version(void) { return 1; }
#endif
#endif
#ifdef IFN_SMALL_DECODE_TILE
#if !defined(IFN_SMALL_LONG_PROMPT) || !defined(IFN_SMALL_QUERY_TILE) || !defined(IFN_SMALL_PROMPT_SOFTMAX) || defined(IFN_SMALL_SCALAR_ATTENTION)
#error "Decode tiles require contiguous KV, tiled scores and ordered parallel softmax"
#endif
#ifdef IFN_SMALL_DECODE_CLIP
extern "C" int ifn_small_cuda_decode_tile_version(void) { return 3; }
#elif defined(IFN_SMALL_DECODE_PRODUCTS)
extern "C" int ifn_small_cuda_decode_tile_version(void) { return 2; }
#else
extern "C" int ifn_small_cuda_decode_tile_version(void) { return 1; }
#endif
#endif

#ifdef IFN_SMALL_FLASH
extern "C" int ifn_small_cuda_flash_version(void) { return 1; }
#endif

#ifdef IFN_SMALL_FLASH_512
#if !defined(IFN_SMALL_FLASH) || IFN_SMALL_ATTENTION_TILE != 512
#error "Grouped flash requires 512-row Small prompt attention"
#endif
extern "C" int ifn_small_cuda_flash_group(void) { return 512; }
#endif

#ifdef IFN_SMALL_DIRECT_128
#if !defined(IFN_SMALL_DENSE_TC) || !defined(IFN_SMALL_DENSE_DIRECT) || IFN_SMALL_ATTENTION_TILE != 512
#error "128-row direct products require the 512-row BF16 attention experiment"
#endif
extern "C" int ifn_small_cuda_dense_chunk(void) { return 128; }
#endif

#ifdef IFN_SMALL_DENSE_TC
#include "inkling2_small_dense_tc.cuh"
extern "C" int ifn_small_cuda_dense_parts(void) { return ifn_dense_parts; }
#endif

namespace {
constexpr int ifn_small_heads = 48;
constexpr int ifn_small_head = 128;
// Bound score storage independently of projection width. Preserve the
// 128-row control's flash threshold, split boundaries and sliding offsets.
constexpr int ifn_small_score_rows = IFN_SMALL_ATTENTION_ROWS > 128 ? 128 : IFN_SMALL_ATTENTION_ROWS;
constexpr int ifn_small_kv_heads = 8;
constexpr int ifn_small_kv = ifn_small_kv_heads * ifn_small_head;
constexpr int ifn_small_q = ifn_small_heads * ifn_small_head;
constexpr int ifn_small_rel = 16;
// Three convolution lags plus up to three rejected target inputs.
constexpr int ifn_small_history_slots = 6;
constexpr int ifn_small_window = 1024;
static_assert(ifn_small_heads == IFN_SMALL_MODEL_HEADS &&
              ifn_small_head == IFN_SMALL_MODEL_HEAD && ifn_small_kv == IFN_SMALL_MODEL_KV &&
              ifn_small_rel == IFN_SMALL_MODEL_REL && ifn_small_window == IFN_SMALL_MODEL_WINDOW,
              "Small attention layout mismatch");
constexpr size_t ifn_small_matrix_bytes = size_t(ifn_small_q) * IFN_SMALL_WIDTH * 2;

#if defined(IFN_SMALL_KEY_FIRST) && !defined(IFN_SMALL_PACK_GATE)
#error "Key-first scheduling requires packed peer projections"
#endif

// All three BF16 projections consume the same query input. Keep complete
// output rows contiguous in gate, relative, sink order on the peer.
#ifdef IFN_SMALL_PACK_GATE
#ifndef IFN_SMALL_PEER_GATE
#error "Packed gate requires peer gate ownership"
#endif
constexpr bool ifn_small_pack_gate = true;
#else
constexpr bool ifn_small_pack_gate = false;
#endif
constexpr int ifn_small_gate_rows = ifn_small_q +
    (ifn_small_pack_gate ? ifn_small_heads * (ifn_small_rel + 1) : 0);
constexpr size_t ifn_small_gate_bytes = ifn_small_matrix_bytes +
    size_t(ifn_small_gate_rows - ifn_small_q) * IFN_SMALL_WIDTH * 2;

// Shared only by lanes bound to the same checkpoint and stage owner.
// Creation, lazy uploads, forwards and retirement are serialized per stage.
struct ifn_small_dense_bank {
    unsigned users = 1;
    bool retained = false, constants = false;
    int gpu = 0, first = 0, end = 0;
    bool failed = false;
    __nv_bfloat16 *matrix[IFN_SMALL_LAYERS][22]{};
#ifdef IFN_SMALL_PEER_GATE
    cudaStream_t gate_stream = nullptr;
    float *gate_rows = nullptr, *gate_host = nullptr;
    cudaEvent_t gate_ready = nullptr;
    __nv_bfloat16 *gate_weights[IFN_SMALL_LAYERS]{};
#endif
};

#ifdef IFN_SMALL_LOCAL_KV
#if !defined(IFN_SMALL_PAIR_TILE) || !defined(IFN_SMALL_DECODE_TILE)
#error "Compact local KV requires tiled single and paired decode"
#endif
#include "inkling2_small_local_kv.h"
static_assert(ifn_small_window == IFN_SMALL_LOCAL_WINDOW && IFN_SMALL_ATTENTION_ROWS <= 512);
#endif

struct ifn_small_cuda_sequence {
#ifdef IFN_SMALL_LOCAL_KV
    int kv_origin[IFN_SMALL_LAYERS]{};
#endif
#ifdef IFN_SMALL_PEER_GATE
    int staged_gate[3] = {-1, -1, -1}; // Checkpoint slots 3, 4 and 5.
#endif
    int committed = 0;
    int gpu = 0, capacity = 0, first = 0, end = 0;
    size_t kv_offset[IFN_SMALL_LAYERS]{};
    int kv_capacity[IFN_SMALL_LAYERS]{};
    ifn_small_dense_bank *dense = nullptr;
    bool attention_post = false;
    int next_attention[IFN_SMALL_LAYERS]{};
    int next_conv[IFN_SMALL_LAYERS][2]{};
    bool failed = false;
    cudaStream_t stream = nullptr;
#ifdef IFN_SMALL_DENSE_TC
    cublasHandle_t blas = nullptr;
    ifn_small_dense_tc *tc = nullptr;
#endif
    float *kv = nullptr, *kv_conv = nullptr, *post_conv = nullptr;
    float *scratch = nullptr;
    __nv_bfloat16 *matrix = nullptr, *bias = nullptr, *clip = nullptr;
};

#define IFN_SMALL_CUDA_TRY(operation)                                                              \
    do {                                                                                           \
        auto ifn_error = (operation);                                                              \
        if (ifn_error != cudaSuccess)                                                              \
            return ifn_error;                                                                      \
    } while (0)

// Grouped launches read immutable input and write a distinct output.
// Only the first tile reads the incoming ring and commits the six
// outgoing slots needed for MTP rewind. Other tiles read their three
// predecessors directly from the same input, even across ring wraps.
constexpr int ifn_small_conv_rows = 8;
dim3 ifn_small_conv_grid(int width, int rows) {
#ifdef IFN_SMALL_TILE_CONV
    return dim3((width + 127) / 128, (rows + ifn_small_conv_rows - 1) / ifn_small_conv_rows);
#else
    (void)rows;
    return dim3((width + 127) / 128);
#endif
}

template<bool Grouped = false>
__global__ void ifn_small_state_conv(const float *input, const __nv_bfloat16 *weights,
                                     const float *dynamic, float *history, float *out, int width,
                                     int position, int count = 1) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width)
        return;
#ifdef IFN_SMALL_TILE_CONV
    const bool tiled = Grouped && gridDim.y > 1;
#else
    constexpr bool tiled = false;
#endif
    const int first = tiled ? int(blockIdx.y) * ifn_small_conv_rows : 0;
    auto previous = [&](int lag) {
        if (first)
            return input[(first - lag) * width + c];
        return position >= lag ? history[((position - lag) % ifn_small_history_slots) * width + c]
                               : 0.0f;
    };
    float h3 = previous(3), h2 = previous(2), h1 = previous(1);
    const int rows = Grouped ? count : 1;
    const int end = tiled ? min(rows, first + ifn_small_conv_rows) : rows;
    for (int row = first; row < end; ++row) {
        const float current = input[row * width + c];
        float sum = 0.0f;
        if (dynamic) {
            const float values[] = {current, h1, h2, h3};
            const float *taps = dynamic + row * ifn_small_kv_heads * 4 + (c / ifn_small_head) * 4;
#pragma unroll
            for (int lag = 0; lag < 4; ++lag)
                sum += (__bfloat162float(weights[lag * width + c]) + taps[lag]) * values[lag];
            out[row * width + c] = (sum + current) / 3.0f;
        } else {
            const float values[] = {h3, h2, h1, current};
#pragma unroll
            for (int tap = 0; tap < 4; ++tap)
                sum += __bfloat162float(weights[4 * c + tap]) * values[tap];
            out[row * width + c] = (sum + current) * 0.44721359549995794f;
        }
        if (!tiled && row >= rows - ifn_small_history_slots)
            history[((position + row) % ifn_small_history_slots) * width + c] = current;
        h3 = h2;
        h2 = h1;
        h1 = current;
    }
    if (tiled && first == 0) {
        for (int row = rows - ifn_small_history_slots; row < rows; ++row)
            history[((position + row) % ifn_small_history_slots) * width + c] = input[row * width + c];
    }
}

__device__ void ifn_small_clip(float *x, const __nv_bfloat16 *weights, int width, float threshold,
                               float multiplier) {
    float sum = 0.0f;
    for (int i = 0; i < width; ++i) {
        if (weights)
            x[i] *= __bfloat162float(weights[i]);
        sum += x[i] * x[i];
    }
    const float scale = fminf(1.0f, threshold / (sqrtf(sum) + 1e-6f)) * multiplier;
    for (int i = 0; i < width; ++i)
        x[i] *= scale;
}

__global__ void ifn_small_prepare_kv(float *key, float *value) {
    const int offset = blockIdx.x * ifn_small_kv + threadIdx.x * ifn_small_head;
    key += offset;
    value += offset;
    ifn_small_clip(key, nullptr, ifn_small_head, 22.627416997969522f, 1.0f);
    float sum = 0.0f;
    for (int i = 0; i < ifn_small_head; ++i)
        sum += value[i] * value[i];
    const float scale = 1.0f / sqrtf(sum / ifn_small_head + 1e-6f);
    for (int i = 0; i < ifn_small_head; ++i)
        value[i] *= scale;
}

__device__ float ifn_small_attention_score(const float *query, const float *relative,
                                           const float *key, const __nv_bfloat16 *bias,
                                           int distance) {
    float product = 0.0f, bias_score = 0.0f;
    for (int k = 0; k < ifn_small_head; ++k)
        product += query[k] * key[k];
    for (int r = 0; distance < ifn_small_window && r < ifn_small_rel; ++r)
        bias_score += __bfloat162float(bias[r * ifn_small_window + distance]) * relative[r];
    return product * 0.08838834764831845f + bias_score;
}

#ifdef IFN_SMALL_SCALAR_ATTENTION
__global__ void ifn_small_attention_state(float *query, float *relative, const float *gate,
                                          const float *sink, const float *keys, const float *values,
                                          const __nv_bfloat16 *clip, const __nv_bfloat16 *bias,
                                          int capacity, int position, bool dynamic, float *scores,
                                          float *out) {
    const int head = threadIdx.x;
    const int start = head * ifn_small_head;
    const int rel_start = head * ifn_small_rel;
    const int kv_start = head / (ifn_small_heads / ifn_small_kv_heads) * ifn_small_head;
    const int span = dynamic ? capacity : min(capacity, ifn_small_window);
    const int count = min(position + 1, span), first = position + 1 - count;
    const float tau =
        dynamic ? 1.0f + 0.1f * logf(fmaxf(float(position + 1) / 8192.0f, 1.0f)) : 1.0f;
    query += start;
    relative += rel_start;
    scores += size_t(head) * capacity;
    out += start;
    ifn_small_clip(query, clip + start, ifn_small_head, 22.627416997969522f, tau);
    ifn_small_clip(relative, clip + ifn_small_q + rel_start, ifn_small_rel, 8.0f, tau);
    float max_score = sink[head];
    for (int i = 0; i < count; ++i) {
        const int distance = count - i - 1;
        const float *key = keys + ((first + i) % capacity) * ifn_small_kv + kv_start;
        scores[i] = ifn_small_attention_score(query, relative, key, bias, distance);
        max_score = fmaxf(max_score, scores[i]);
    }
    float total = expf(sink[head] - max_score);
    for (int i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - max_score);
        total += scores[i];
    }
    for (int k = 0; k < ifn_small_head; ++k)
        out[k] = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float *value = values + ((first + i) % capacity) * ifn_small_kv + kv_start;
        const float weight = scores[i] / total;
        for (int k = 0; k < ifn_small_head; ++k)
            out[k] += weight * value[k];
    }
    for (int k = 0; k < ifn_small_head; ++k) {
        const float x = gate[start + k], e = expf(-fabsf(x));
        out[k] *= x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    }
}

#else
#ifdef IFN_SMALL_QUERY_TILE
#ifdef IFN_SMALL_DECODE_CLIP
// A single row leaves the prompt grid with only one block. Give each
// head and relative vector a block, retaining the serial FP32 sum.
template<bool Temporal = false>
__global__ void ifn_small_clip_one(float *q, float *rel, const __nv_bfloat16 *clip,
                                   int position, bool dynamic) {
    __shared__ float squares[ifn_small_head];
    __shared__ float scale;
    const bool relative = blockIdx.y != 0;
    const int width = relative ? ifn_small_rel : ifn_small_head;
    const int offset = blockIdx.x * width;
    // A temporal pair has distinct query rows and absolute positions.
    // The clipping coefficients are shared across positions.
    if constexpr (Temporal) {
        q += blockIdx.z * ifn_small_q;
        rel += blockIdx.z * ifn_small_heads * ifn_small_rel;
        position += blockIdx.z;
    }
    float *x = (relative ? rel : q) + offset;
    const int i = threadIdx.x;
    float v = 0.0f;
    if (i < width) {
        v = x[i] * __bfloat162float(clip[(relative ? ifn_small_q : 0) + offset + i]);
        squares[i] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (i == 0) {
        float sum = 0.0f;
        for (int j = 0; j < width; ++j)
            sum = __fadd_rn(sum, squares[j]);
        const float tau = dynamic ? 1.0f + 0.1f * logf(fmaxf(float(position + 1) / 8192.0f, 1.0f)) : 1.0f;
        const float limit = relative ? 8.0f : 22.627416997969522f;
        scale = fminf(1.0f, limit / (sqrtf(sum) + 1e-6f)) * tau;
    }
    __syncthreads();
    if (i < width)
        x[i] = v * scale;
}
#endif

// Clipping mutates the query, so finish it once
// before launching independent key tiles on the same stream.
__global__ void ifn_small_clip_queries(float *q, float *rel, const __nv_bfloat16 *clip, int position, bool dynamic) {
    const int row = blockIdx.x, head = threadIdx.x;
    const float tau = dynamic ? 1.0f + 0.1f * logf(fmaxf(float(position + row + 1) / 8192.0f, 1.0f)) : 1.0f;
    ifn_small_clip(q + row * ifn_small_q + head * ifn_small_head, clip + head * ifn_small_head,
                   ifn_small_head, 22.627416997969522f, tau);
    ifn_small_clip(rel + (row * ifn_small_heads + head) * ifn_small_rel,
                   clip + ifn_small_q + head * ifn_small_rel, ifn_small_rel, 8.0f, tau);
}

#ifdef IFN_SMALL_DECODE_GQA
// A single position has six queries per KV head. One warp per query
// shares the same 32 keys, retaining the ordered FP32 dot per lane.
constexpr int ifn_small_queries_per_kv = ifn_small_heads / ifn_small_kv_heads;
static_assert(ifn_small_queries_per_kv * ifn_small_kv_heads == ifn_small_heads);

template<int Rows = 1>
__global__ void ifn_small_decode_scores(const float *query, const float *relative, const float *keys,
                                        const __nv_bfloat16 *bias, int capacity, int position,
                                        int first, float *scores, bool dynamic = true) {
    __shared__ float tile[32][ifn_small_head + 1];
    const int base = first + blockIdx.x * 32;
    const int count = min(32, position + Rows - base);
    const int kv = blockIdx.y;
    for (int i = threadIdx.x; i < count * ifn_small_head; i += blockDim.x) {
        const int row = i / ifn_small_head, channel = i % ifn_small_head;
        tile[row][channel] = keys[(base + row) * ifn_small_kv + kv * ifn_small_head + channel];
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    if (lane < count) {
        const int head = kv * ifn_small_queries_per_kv + threadIdx.x / 32;
        // Each temporal query shares this KV tile, with its own causal bounds.
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int begin = r && !dynamic ? max(0, position + r + 1 - ifn_small_window) : first;
            const int key = base + lane;
            const int index = r * ifn_small_heads + head;
            if (key >= begin && key <= position + r)
                scores[size_t(index) * capacity + (key - begin)] =
                    ifn_small_attention_score(query + index * ifn_small_head,
                                              relative + index * ifn_small_rel, tile[lane], bias,
                                              position + r - key);
        }
    }
}
#endif

__global__ void ifn_small_score_tile(const float *query, const float *relative, const float *keys,
                                      const __nv_bfloat16 *bias, int capacity, int position,
                                      int rows, bool dynamic, float *scores) {
    // One contiguous head per load. Padding makes the transposed reads
    // bank-independent. Each warp covers four queries over the same keys.
    __shared__ float tile[32][ifn_small_head + 1];
    const int head = blockIdx.y;
    const int base = (dynamic ? 0 : max(0, position + 1 - ifn_small_window)) + blockIdx.x * 32;
    const int kv = head / (ifn_small_heads / ifn_small_kv_heads);
    const int end = min(rows, int(blockIdx.z + 1) * 16);
    for (int i = 0; i < 32 && base + i < position + end; ++i)
        tile[i][threadIdx.x] = keys[(base + i) * ifn_small_kv + kv * ifn_small_head + threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x % 32, key = base + lane;
    const int first = blockIdx.z * 16 + (threadIdx.x / 32) * 4;
    if (key >= position + end || first >= end)
        return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = first + i;
        const int begin = dynamic ? 0 : max(0, position + row + 1 - ifn_small_window);
        if (row < end && key >= begin && key <= position + row) {
            const int index = row * ifn_small_heads + head;
            scores[size_t(index) * capacity + (key - begin)] =
                ifn_small_attention_score(query + index * ifn_small_head, relative + index * ifn_small_rel,
                                          tile[lane], bias, position + row - key);
        }
    }
}

#endif

// As in Mini, distribute heads across blocks and channels across threads.
// Keep the original accumulation order within each score, softmax and channel.
template<bool Prompt = false, bool Shared = Prompt, bool Precomputed = false>
__global__ void ifn_small_attention_state(float *query, float *relative, const float *gate,
                                          const float *sink, const float *keys, const float *values,
                                          const __nv_bfloat16 *clip, const __nv_bfloat16 *bias,
                                          int capacity, int position, bool dynamic, float *scores,
                                          float *out) {
    if constexpr (Prompt) {
        // All keys are prepared. Limit each query to its own causal prefix.
        const int row = blockIdx.y;
        position += row;
        query += row * ifn_small_q;
        relative += row * ifn_small_heads * ifn_small_rel;
        gate += row * ifn_small_q;
        sink += row * ifn_small_heads;
        out += row * ifn_small_q;
    }
    const int head = blockIdx.x, channel = threadIdx.x;
    const int start = head * ifn_small_head, rel_start = head * ifn_small_rel;
    const int kv_start = head / (ifn_small_heads / ifn_small_kv_heads) * ifn_small_head;
    const int span = dynamic ? capacity : min(capacity, ifn_small_window);
    const int count = min(position + 1, span), first = position + 1 - count;
    query += start;
    relative += rel_start;
    if constexpr (Shared) {
        extern __shared__ float local_scores[];
        scores = local_scores;
    } else if constexpr (Prompt) {
        scores += (size_t(blockIdx.y) * ifn_small_heads + head) * capacity;
    } else {
        scores += size_t(head) * capacity;
    }
    __shared__ float total;
    if constexpr (!Precomputed) {
        if (channel == 0) {
            const float tau =
                dynamic ? 1.0f + 0.1f * logf(fmaxf(float(position + 1) / 8192.0f, 1.0f)) : 1.0f;
            ifn_small_clip(query, clip + start, ifn_small_head, 22.627416997969522f, tau);
            ifn_small_clip(relative, clip + ifn_small_q + rel_start, ifn_small_rel, 8.0f, tau);
        }
        __syncthreads();
        for (int i = channel; i < count; i += ifn_small_head) {
            const float *key = keys + ((first + i) % capacity) * ifn_small_kv + kv_start;
            scores[i] = ifn_small_attention_score(query, relative, key, bias, count - i - 1);
        }
        __syncthreads();
    }
#ifdef IFN_SMALL_PROMPT_SOFTMAX
    if constexpr (Prompt) {
        // Max is order-independent for finite scores. Keep the denominator
        // in causal FP32 order, including the sink as its first addend.
        __shared__ float maxima[ifn_small_head / 32];
        float peak = sink[head];
        for (int i = channel; i < count; i += ifn_small_head)
            peak = fmaxf(peak, scores[i]);
        for (int delta = 16; delta; delta /= 2)
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, delta));
        if (channel % 32 == 0)
            maxima[channel / 32] = peak;
        __syncthreads();
        peak = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
        for (int i = channel; i < count; i += ifn_small_head)
            scores[i] = expf(scores[i] - peak);
        __syncthreads();
        if (channel == 0) {
            float sum = expf(sink[head] - peak);
#pragma unroll 8
            for (int i = 0; i < count; ++i)
                sum += scores[i];
            total = sum;
        }
        __syncthreads();
        // One division per position, shared by all 128 output channels.
        for (int i = channel; i < count; i += ifn_small_head)
            scores[i] /= total;
        __syncthreads();
    } else
#endif
    {
        if (channel == 0) {
            float max_score = sink[head];
            for (int i = 0; i < count; ++i)
                max_score = fmaxf(max_score, scores[i]);
            float sum = expf(sink[head] - max_score);
            for (int i = 0; i < count; ++i) {
                scores[i] = expf(scores[i] - max_score);
                sum += scores[i];
            }
            total = sum;
        }
        __syncthreads();
    }
#ifdef IFN_SMALL_VALUE_HEADS
    if constexpr (Precomputed)
        return; // Normalized scores feed a separate grouped value pass.
#endif
    float result = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float *value = values + ((first + i) % capacity) * ifn_small_kv + kv_start;
#ifdef IFN_SMALL_PROMPT_SOFTMAX
        const float weight = Prompt ? scores[i] : scores[i] / total;
#else
        const float weight = scores[i] / total;
#endif
        result += weight * value[channel];
    }
    const float x = gate[start + channel], e = expf(-fabsf(x));
    out[start + channel] = result * (x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
}

#ifdef IFN_SMALL_VALUE_HEADS
#if !defined(IFN_SMALL_PROMPT_SOFTMAX) || !defined(IFN_SMALL_QUERY_TILE)
#error "Grouped values need normalized scores and contiguous prompt KV"
#endif
#ifdef IFN_SMALL_DECODE_PRODUCTS
// Single query, contiguous KV. Parallelize products across positions.
// Only warp zero accumulates, in the original causal order.
__device__ __forceinline__ void ifn_small_value_row(const float *scores, const float *values,
                                                     const float *gate, float *out, int capacity,
                                                     int position, bool dynamic) {
    constexpr int tile = 64, lanes = 8;
    __shared__ float partial[tile][32];
    const int head = blockIdx.x;
    const int channel = blockIdx.y * 32 + threadIdx.x;
    const int kv = head / (ifn_small_heads / ifn_small_kv_heads);
    const int end = position + 1;
    const int count = dynamic ? end : min(end, ifn_small_window);
    scores += size_t(head) * capacity;
    values += (end - count) * ifn_small_kv + kv * ifn_small_head + channel;
    float sum = 0.0f;
    for (int base = 0; base < count; base += tile) {
#pragma unroll
        for (int j = 0; j < tile; j += lanes) {
            const int r = j + threadIdx.y;
            const int i = base + r;
            if (i < count)
                partial[r][threadIdx.x] = __fmul_rn(values[i * ifn_small_kv], scores[i]);
        }
        __syncthreads();
        if (threadIdx.y == 0) {
            if (base + tile <= count) {
#pragma unroll
                for (int i = 0; i < tile; ++i)
                    sum = __fadd_rn(sum, partial[i][threadIdx.x]);
            } else {
                for (int i = 0; i < count - base; ++i)
                    sum = __fadd_rn(sum, partial[i][threadIdx.x]);
            }
        }
        __syncthreads();
    }
    if (threadIdx.y == 0) {
        const int index = head * ifn_small_head + channel;
        const float x = gate[index], e = expf(-fabsf(x));
        out[index] = sum * (x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
    }
}

[[maybe_unused]] __global__ void ifn_small_value_products(const float *scores, const float *values,
                                        const float *gate, float *out, int capacity,
                                        int position, bool dynamic) {
    ifn_small_value_row(scores, values, gate, out, capacity, position, dynamic);
}

#ifdef IFN_SMALL_VALUE_LOOKAHEAD
// Eight warps load the next tile into registers while publishing products.
// Warp eight consumes the previous tile in causal order. The block barrier
// publishes one buffer and retires the other. The last iteration drains it.
template<bool Temporal = false>
__global__ void ifn_small_pipeline_values(const float *scores, const float *values, const float *gate,
                                          float *out, int capacity, int position, bool dynamic) {
    if constexpr (Temporal) {
        position += blockIdx.z;
        scores += size_t(blockIdx.z) * ifn_small_heads * capacity;
        gate += blockIdx.z * ifn_small_q;
        out += blockIdx.z * ifn_small_q;
    }
    constexpr int tile = 128, lanes = 8;
    __shared__ float partial[2][tile][32];
    const int head = blockIdx.x;
    const int channel = blockIdx.y * 32 + threadIdx.x;
    const int kv = head / (ifn_small_heads / ifn_small_kv_heads);
    const int end = position + 1;
    const int count = dynamic ? end : min(end, ifn_small_window);
    scores += size_t(head) * capacity;
    values += (end - count) * ifn_small_kv + kv * ifn_small_head + channel;
    float sum = 0.0f;
    int slot = 0;
    float v[tile / lanes] = {}, weight[tile / lanes] = {};
    if (threadIdx.y < lanes) {
#pragma unroll
        for (int j = 0; j < tile; j += lanes) {
            const int i = j + threadIdx.y;
            if (i < count) {
                v[j / lanes] = values[i * ifn_small_kv];
                weight[j / lanes] = scores[i];
            }
        }
    }
    for (int base = 0; base < count + tile; base += tile) {
        if (threadIdx.y < lanes) {
#pragma unroll
            for (int j = 0; j < tile; j += lanes) {
                const int r = j + threadIdx.y;
                const int i = base + r;
                const float p = __fmul_rn(v[j / lanes], weight[j / lanes]);
                if (i + tile < count) {
                    v[j / lanes] = values[(i + tile) * ifn_small_kv];
                    weight[j / lanes] = scores[i + tile];
                }
                partial[slot][r][threadIdx.x] = p;
            }
        } else if (base) {
            if (base <= count) {
#pragma unroll
                for (int j = 0; j < tile; ++j)
                    sum = __fadd_rn(sum, partial[slot ^ 1][j][threadIdx.x]);
            } else {
                for (int j = 0; j < count - base + tile; ++j)
                    sum = __fadd_rn(sum, partial[slot ^ 1][j][threadIdx.x]);
            }
        }
        __syncthreads();
        slot ^= 1;
    }
    if (threadIdx.y == lanes) {
        const int index = head * ifn_small_head + channel;
        const float x = gate[index], e = expf(-fabsf(x));
        out[index] = sum * (x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
    }
}
#endif

#ifdef IFN_SMALL_PAIR_VALUES
struct ifn_small_value_lane {
    const float *scores, *values;
    int capacity, position;
};

__global__ void ifn_small_pair_values(ifn_small_value_lane first, ifn_small_value_lane second,
                                     const float *gate, float *out, bool dynamic) {
    const auto lane = blockIdx.z ? second : first;
    const int offset = blockIdx.z * ifn_small_q;
    ifn_small_value_row(lane.scores, lane.values, gate + offset, out + offset,
                        lane.capacity, lane.position, dynamic);
}
#endif
#endif

// Neighbouring heads in one KV group share the causal interval. Load each
// value once and preserve the order of every channel's FP32 sum.
constexpr int ifn_value_heads = IFN_SMALL_VALUE_HEADS;
static_assert((ifn_small_heads / ifn_small_kv_heads) % ifn_value_heads == 0);

#ifdef IFN_SMALL_VALUE_ROWS
constexpr int ifn_value_rows = IFN_SMALL_VALUE_ROWS;
static_assert(ifn_value_rows == 2 || ifn_value_rows == 4);
#else
constexpr int ifn_value_rows = 1;
#endif

template<int Rows>
__global__ void ifn_small_grouped_values(const float *scores, const float *values,
                                         const float *gate, float *out, int capacity,
                                         int position, bool dynamic) {
    const int row = blockIdx.y * Rows, channel = threadIdx.x;
    const int head = blockIdx.x * ifn_value_heads;
    const int kv = head / (ifn_small_heads / ifn_small_kv_heads);
    const int end = position + row + 1;
    const int count = dynamic ? end : min(end, ifn_small_window);
    const int base = row * ifn_small_heads + head;
    scores += size_t(base) * capacity;
    values += (end - count) * ifn_small_kv + kv * ifn_small_head + channel;
    // Multiple rows share the first query's entire prefix only under
    // global attention. Finish each query's causal suffix separately.
    float sums[Rows][ifn_value_heads]{};
#pragma unroll 4
    for (int i = 0; i < count; ++i) {
        const float v = values[i * ifn_small_kv];
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
            for (int h = 0; h < ifn_value_heads; ++h)
                sums[r][h] += scores[(r * ifn_small_heads + h) * capacity + i] * v;
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int h = 0; h < ifn_value_heads; ++h) {
            const int offset = r * ifn_small_heads + h;
            float sum = sums[r][h];
            for (int i = count; i < count + r; ++i)
                sum += scores[offset * capacity + i] * values[i * ifn_small_kv];
            const int index = (base + offset) * ifn_small_head + channel;
            const float x = gate[index], e = expf(-fabsf(x));
            out[index] = sum * (x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
        }
    }
}
#endif

#ifdef IFN_SMALL_FLASH
#if !defined(IFN_SMALL_ATTENTION_TILE) || !defined(IFN_SMALL_QUERY_TILE)
#error "Small flash needs contiguous wide prefill tiles"
#endif
#include "project_maya/inkling2_small_flash.cuh"
#endif

#ifdef IFN_SMALL_FLASH_512
// Each CTA still owns 64 causal queries with the original split count.
// Only group complete tiles past the flash threshold. Budget Q, K/V,
// bias and four global split results against the 128-row score scratch.
static int ifn_small_flash_tile(int position, int count, int capacity) {
    constexpr int rows = IFN_SMALL_ATTENTION_ROWS, minimum = 8192;
    constexpr int packed_q = rows * ifn_small_q / 2;
    constexpr int partial = rows * ifn_small_heads * (ifn_small_window + 4 * (kFaD + 2));
    constexpr int spare = ifn_small_score_rows * ifn_small_heads - ifn_small_kv;
    static_assert(packed_q + partial <= minimum * spare);
    return position >= 2048 && count == rows && capacity >= minimum ? rows : ifn_small_score_rows;
}
#endif

cudaError_t ifn_small_prompt_attention(float *query, float *relative, const float *gate, const float *sink,
                                       const float *keys, const float *values, const __nv_bfloat16 *clip,
                                       const __nv_bfloat16 *bias, int capacity, int position, int count,
                                       bool dynamic, float *scores, float *out, cudaStream_t stream,
                                       [[maybe_unused]] bool defer_values = false,
                                       [[maybe_unused]] int origin = 0) {
    const dim3 grid(ifn_small_heads, count);
    const int end = position + count;
#ifdef IFN_SMALL_QUERY_TILE
    // Multi-row callers guarantee a contiguous (not wrapped) KV prefix.
    // Avoid two extra launches when there are very few keys to reuse.
    bool tiled = count > 2 || end + origin > 8192;
#ifdef IFN_SMALL_DECODE_PRODUCTS
    tiled |= count == 1 && end >= ifn_small_window;
#ifdef IFN_SMALL_SUFFIX_WINDOW
#if !defined(IFN_SMALL_SUFFIX_SCORES) || !defined(IFN_SMALL_SUFFIX_VALUES) || !defined(IFN_SMALL_SUFFIX_CLIP)
#error "Window dispatch needs two-position clipping, scores and values"
#endif
    // Include a two-row prefill tail. The second query can slide one key
    // farther than the first, even at the first full local window.
    tiled |= count == 2 && end >= ifn_small_window;
#endif
#endif
    if (end > 32 && tiled) {
#ifdef IFN_SMALL_DECODE_CLIP
        if (count == 1)
            ifn_small_clip_one<<<dim3(ifn_small_heads, 2), ifn_small_head, 0, stream>>>(
                query, relative, clip, position, dynamic);
#ifdef IFN_SMALL_SUFFIX_CLIP
#ifdef IFN_SMALL_SUFFIX_QUAD_TILE
        else if (count == 4)
            ifn_small_clip_one<true><<<dim3(ifn_small_heads, 2, 4), ifn_small_head, 0, stream>>>(
                query, relative, clip, position, dynamic);
#endif
        else if (count == 2)
            ifn_small_clip_one<true><<<dim3(ifn_small_heads, 2, 2), ifn_small_head, 0, stream>>>(
                query, relative, clip, position, dynamic);
#endif
        else
#endif
            ifn_small_clip_queries<<<count, ifn_small_heads, 0, stream>>>(query, relative, clip, position, dynamic);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_FLASH
        if (end + origin >= 2048 && count % 64 == 0)
            return ifn_flash_prompt(query, relative, gate, sink, keys, values, bias, capacity,
                                    position, count, dynamic, scores, out, stream);
#endif
        const int first = dynamic || position < ifn_small_window ? 0 : position + 1 - ifn_small_window;
        const int key_tiles = (end - first + 31) / 32;
#ifdef IFN_SMALL_DECODE_GQA
        if (count == 1) {
            ifn_small_decode_scores<<<dim3(key_tiles, ifn_small_kv_heads), 32 * ifn_small_queries_per_kv,
                                      0, stream>>>(query, relative, keys, bias, capacity, position, first, scores);
        }
#ifdef IFN_SMALL_SUFFIX_SCORES
#ifdef IFN_SMALL_SUFFIX_QUAD_TILE
        else if (count == 4) {
            ifn_small_decode_scores<4><<<dim3(key_tiles, ifn_small_kv_heads), 32 * ifn_small_queries_per_kv,
                                         0, stream>>>(query, relative, keys, bias, capacity, position,
                                                      first, scores, dynamic);
        }
#endif
        else if (count == 2) {
            ifn_small_decode_scores<2><<<dim3(key_tiles, ifn_small_kv_heads), 32 * ifn_small_queries_per_kv,
                                            0, stream>>>(query, relative, keys, bias, capacity, position,
                                                         first, scores, dynamic);
        }
#endif
        else
#endif
        {
            const dim3 tiles(key_tiles, ifn_small_heads, (count + 15) / 16);
            ifn_small_score_tile<<<tiles, 128, 0, stream>>>(query, relative, keys, bias, capacity, position,
                                                           count, dynamic, scores);
        }
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        ifn_small_attention_state<true, false, true><<<grid, ifn_small_head, 0, stream>>>(
            query, relative, gate, sink, keys, values, clip, bias, capacity, position, dynamic, scores, out);
#ifdef IFN_SMALL_VALUE_HEADS
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_DECODE_PRODUCTS
        if (count == 1) {
            if (defer_values)
                return cudaSuccess;
#ifdef IFN_SMALL_VALUE_LOOKAHEAD
            ifn_small_pipeline_values<<<dim3(ifn_small_heads, ifn_small_head / 32), dim3(32, 9), 0, stream>>>(
                scores, values, gate, out, capacity, position, dynamic);
#else
            ifn_small_value_products<<<dim3(ifn_small_heads, ifn_small_head / 32), dim3(32, 8), 0, stream>>>(
                scores, values, gate, out, capacity, position, dynamic);
#endif
            return cudaGetLastError();
        }
#endif
#ifdef IFN_SMALL_SUFFIX_VALUES
#if !defined(IFN_SMALL_LOOKUP_TARGET) || !defined(IFN_SMALL_VALUE_LOOKAHEAD)
#error "Temporal values require the suffix target and pipelined scalar products"
#endif
        // All score rows are normalized. Each temporal query sees a different
        // causal prefix of the same KV bank, including at a sliding boundary.
#ifdef IFN_SMALL_SUFFIX_QUAD_TILE
        if (count == 2 || count == 4) {
#else
        if (count == 2) {
#endif
            ifn_small_pipeline_values<true><<<dim3(ifn_small_heads, ifn_small_head / 32, count), dim3(32, 9), 0, stream>>>(
                scores, values, gate, out, capacity, position, dynamic);
            return cudaGetLastError();
        }
#endif
        constexpr int groups = ifn_small_heads / ifn_value_heads;
        if (dynamic && count % ifn_value_rows == 0) {
            ifn_small_grouped_values<ifn_value_rows><<<dim3(groups, count / ifn_value_rows), ifn_small_head, 0, stream>>>(
                scores, values, gate, out, capacity, position, dynamic);
        } else {
            ifn_small_grouped_values<1><<<dim3(groups, count), ifn_small_head, 0, stream>>>(
                scores, values, gate, out, capacity, position, dynamic);
        }
#endif
        return cudaGetLastError();
    }
#elif defined(IFN_SMALL_EXTENDED_PROMPT)
    if (dynamic) {
        ifn_small_attention_state<true, false><<<grid, ifn_small_head, 0, stream>>>(
            query, relative, gate, sink, keys, values, clip, bias, capacity, position, dynamic, scores, out);
        return cudaGetLastError();
    }
#else
    (void)scores;
    static_assert(IFN_SMALL_MAX_DEVICE_CONTEXT * sizeof(float) + sizeof(float) <= 48 * 1024,
                  "attention scores exceed the default block shared memory budget");
#endif
    const size_t bytes = sizeof(float) * (dynamic || end < ifn_small_window ? end : ifn_small_window);
    ifn_small_attention_state<true><<<grid, ifn_small_head, bytes, stream>>>(
        query, relative, gate, sink, keys, values, clip, bias, capacity, position, dynamic, nullptr, out);
    return cudaGetLastError();
}
#endif

// Use checkpoint slots for both projections and immutable layer constants.
// The two clip scales (7 and 8) share one contiguous device allocation.
// With no bank the caller supplies the usual transient scratch destination.
cudaError_t ifn_small_stage_bf16(cudaStream_t stream, ifn_small_dense_bank *bank,
                                 int layer, int slot, const uint8_t *weights, size_t bytes,
                                 __nv_bfloat16 *&dst, const uint8_t *tail = nullptr, size_t extra = 0) {
    if (bank) {
        auto &resident = bank->matrix[layer][slot];
        if (resident) {
            dst = resident;
            return cudaSuccess;
        }
        IFN_SMALL_CUDA_TRY(cudaMalloc(&resident, bytes + extra));
        dst = resident;
    }
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(dst, weights, bytes, cudaMemcpyHostToDevice, stream));
    if (extra)
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(dst + bytes / sizeof(*dst), tail, extra,
                                           cudaMemcpyHostToDevice, stream));
    return cudaSuccess;
}

#ifdef IFN_SMALL_WIDE_DENSE
#include "inkling2_small_dense_tile.cuh"
#endif

cudaError_t ifn_small_device_bf16(ifn_small_cuda_sequence *s, const uint8_t *weights, int rows,
                                  const float *input, int cols, float *out, int layer, int slot, int count) {
    __nv_bfloat16 *matrix = s->matrix;
#ifdef IFN_SMALL_PEER_GATE
    // Immutable dense constants never borrow matrix. Keep one local layer
    // here across successive prompt windows, retaining decode weights only on peer.
    const bool staged = slot == 4 || (ifn_small_pack_gate && (slot == 3 || slot == 5));
    if (staged && s->dense && s->dense->retained && s->dense->constants && s->gpu < 2) {
        const int offset = slot == 4 ? 0 : ifn_small_q + (slot == 3 ? 0 : ifn_small_heads * ifn_small_rel);
        matrix += size_t(offset) * IFN_SMALL_WIDTH;
        if (layer != s->staged_gate[slot - 3]) {
            IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(matrix, weights, size_t(rows) * cols * 2,
                                               cudaMemcpyHostToDevice, s->stream));
            s->staged_gate[slot - 3] = layer;
        }
    } else
#endif
    {
        IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(s->stream, s->dense, layer, slot, weights,
                                                size_t(rows) * cols * 2, matrix));
    }
#ifdef IFN_SMALL_DENSE_TC
    // Keep decode, verification, small side projections and paired requests on the control.
    if (rows >= 768 && count >= 16) {
#ifdef IFN_SMALL_DIRECT_128
        // Preserve the control's cuBLAS geometry. Stream order protects the shared operands.
        while (count > 128) {
            IFN_SMALL_CUDA_TRY(ifn_dense_product(s->blas, s->stream, s->tc, matrix, input, out, rows, cols, 128));
            input += 128 * cols;
            out += 128 * rows;
            count -= 128;
        }
#endif
        return ifn_dense_product(s->blas, s->stream, s->tc, matrix, input, out, rows, cols, count);
    }
#endif
#ifdef IFN_SMALL_WIDE_DENSE
    if (count >= 16 && rows % 16 == 0 && cols % 8 == 0) {
        const int tiles = count / 16;
        ifn_small_dense_tile<<<dim3(rows / 16, tiles), 128, 0, s->stream>>>(
            matrix, input, out, rows, cols);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        input += tiles * 16 * cols;
        out += tiles * 16 * rows;
        count %= 16;
    }
#endif
    if (count)
        ifn_cuda::ifn_cuda_launch_bf16_linear(matrix, input, out, count, rows, cols, s->stream);
    return cudaGetLastError();
}
} // namespace

// A retained bank belongs to one stage of one checkpoint. A cohort
// borrows it only through its first lane, then uses ordinary lane sharing.
static cudaError_t ifn_small_dense_free(ifn_small_dense_bank *bank) {
    cudaError_t result = cudaSuccess;
    for (const auto &layer : bank->matrix)
        for (auto *matrix : layer)
            if (matrix) {
                const cudaError_t status = cudaFree(matrix);
                if (result == cudaSuccess)
                    result = status;
            }
#ifdef IFN_SMALL_PEER_GATE
    if (bank->gate_stream) {
        auto check = [&](cudaError_t error) {
            if (result == cudaSuccess)
                result = error;
        };
        const auto device = cudaSetDevice(bank->gpu ^ 1);
        check(device);
        if (device == cudaSuccess) {
            check(cudaStreamSynchronize(bank->gate_stream));
            check(cudaStreamDestroy(bank->gate_stream));
            if (bank->gate_ready)
                check(cudaEventDestroy(bank->gate_ready));
            if (bank->gate_host)
                check(cudaFreeHost(bank->gate_host));
            for (auto *w : bank->gate_weights)
                if (w)
                    check(cudaFree(w));
            if (bank->gate_rows)
                check(cudaFree(bank->gate_rows));
            check(cudaSetDevice(bank->gpu));
        }
    }
#endif
    delete bank;
    return result;
}

static int ifn_small_bind_bank(ifn_small_cuda_sequence *s, ifn_small_dense_bank **slot, bool constants) {
    if (!s || !slot || s->failed || s->dense)
        return cudaErrorInvalidValue;
    for (int i = s->first; i < s->end; ++i)
        if (s->next_attention[i])
            return cudaErrorInvalidValue;
    auto *bank = *slot;
    if (bank) {
        if (!bank->retained || bank->constants != constants || bank->users || bank->failed || bank->gpu != s->gpu ||
            bank->first != s->first || bank->end != s->end)
            return cudaErrorInvalidValue;
        ++bank->users;
    } else {
        bank = new (std::nothrow) ifn_small_dense_bank;
        if (!bank)
            return cudaErrorMemoryAllocation;
        bank->retained = true;
        bank->constants = constants;
        bank->gpu = s->gpu;
        bank->first = s->first;
        bank->end = s->end;
        *slot = bank;
    }
    s->dense = bank;
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_dense_bind(ifn_small_cuda_sequence *s, ifn_small_dense_bank **slot) {
    return ifn_small_bind_bank(s, slot, false);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_dense_bind_constants(ifn_small_cuda_sequence *s, ifn_small_dense_bank **slot) {
    return ifn_small_bind_bank(s, slot, true);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_dense_release(ifn_small_dense_bank **slot) {
    if (!slot || !*slot)
        return cudaSuccess;
    auto *bank = *slot;
    if (!bank->retained || bank->users)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(bank->gpu));
    *slot = nullptr;
    return ifn_small_dense_free(bank);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_sequence_destroy(ifn_small_cuda_sequence *s) {
    if (!s)
        return cudaSuccess;
    cudaError_t result = cudaSetDevice(s->gpu);
    if (result == cudaSuccess && s->stream)
        result = cudaStreamSynchronize(s->stream);
#ifdef IFN_SMALL_DENSE_TC
    if (s->blas && cublasDestroy(s->blas) != CUBLAS_STATUS_SUCCESS && !result)
        result = cudaErrorUnknown;
    if (s->tc) {
        const auto status = cudaFree(s->tc);
        if (!result)
            result = status;
    }
#endif
    for (void *buffer : {static_cast<void *>(s->scratch), static_cast<void *>(s->kv),
                         static_cast<void *>(s->kv_conv), static_cast<void *>(s->post_conv),
                         static_cast<void *>(s->matrix), static_cast<void *>(s->bias),
                         static_cast<void *>(s->clip)}) {
        if (buffer) {
            const cudaError_t status = cudaFree(buffer);
            if (result == cudaSuccess)
                result = status;
        }
    }
    if (s->dense) {
        if (result != cudaSuccess)
            s->dense->failed = true;
        if (--s->dense->users == 0 && !s->dense->retained) {
            const cudaError_t status = ifn_small_dense_free(s->dense);
            if (result == cudaSuccess)
                result = status;
        }
    }
    if (s->stream) {
        const cudaError_t status = cudaStreamDestroy(s->stream);
        if (result == cudaSuccess)
            result = status;
    }
    delete s;
    return result;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_sequence_create_range(int gpu, int capacity, int first, int end, int resident,
                                     ifn_small_cuda_sequence **out) {
    if (!out || capacity < 1 || capacity > IFN_SMALL_MAX_DEVICE_CONTEXT || first < 0 || first >= end ||
        end > IFN_SMALL_LAYERS)
        return cudaErrorInvalidValue;
    *out = nullptr;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    auto *s = new (std::nothrow) ifn_small_cuda_sequence;
    if (!s)
        return cudaErrorMemoryAllocation;
    s->gpu = gpu;
    s->capacity = capacity;
    s->first = first;
    s->end = end;
    if (resident) {
        s->dense = new (std::nothrow) ifn_small_dense_bank;
        if (!s->dense) {
            delete s;
            return cudaErrorMemoryAllocation;
        }
    }
    const int count = end - first;
    size_t kv_elements = 0;
    for (int layer = first; layer < end; ++layer) {
#ifdef IFN_SMALL_LONG_PROMPT
        // A whole tile writes before its earliest query reads. Keep distinct
        // positions in the long-prompt probe, limiting local reads above.
        const int slots = capacity;
#else
        const int slots = (layer + 1) % IFN_SMALL_BLOCK == 0 ? capacity : (capacity < ifn_small_window ? capacity : ifn_small_window);
#endif
        s->kv_offset[layer] = kv_elements;
        s->kv_capacity[layer] = slots;
#ifdef IFN_SMALL_LOCAL_KV
        kv_elements += size_t(2) * ifn_small_local_slots(slots, (layer + 1) % IFN_SMALL_BLOCK == 0) * ifn_small_kv;
#else
        kv_elements += size_t(2) * slots * ifn_small_kv;
#endif
    }
    const size_t row = 2 * IFN_SMALL_WIDTH + 3 * ifn_small_q + ifn_small_heads * ifn_small_rel +
                       ifn_small_heads + ifn_small_kv + 32;
    // Extended global layers need one score vector per simultaneous query.
    // The stream reuses this workspace across tiles and layers.
#if defined(IFN_SMALL_EXTENDED_PROMPT) || defined(IFN_SMALL_QUERY_TILE)
    constexpr size_t score_rows = ifn_small_score_rows;
#else
    constexpr size_t score_rows = 1;
#endif
    const size_t scratch = IFN_SMALL_ATTENTION_ROWS * row + score_rows * ifn_small_heads * capacity;
    const cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
#ifdef IFN_SMALL_DENSE_TC
        if (cublasCreate(&s->blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(s->blas, s->stream) != CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->tc, sizeof(*s->tc)));
#endif
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->kv, sizeof(float) * kv_elements));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->kv_conv, sizeof(float) * 2 * ifn_small_history_slots * count * ifn_small_kv));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->post_conv, sizeof(float) * 2 * ifn_small_history_slots * count * IFN_SMALL_WIDTH));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->scratch, scratch * sizeof(float)));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->matrix, ifn_small_gate_bytes));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&s->bias, 2 * ifn_small_rel * ifn_small_window));
        return cudaMalloc(&s->clip, 2 * (ifn_small_q + ifn_small_heads * ifn_small_rel));
    }();
    if (status != cudaSuccess)
        ifn_small_cuda_sequence_destroy(s);
    else
        *out = s;
    return status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_sequence_create(int gpu, int capacity, ifn_small_cuda_sequence **out) {
    return ifn_small_cuda_sequence_create_range(gpu, capacity, 0, IFN_SMALL_LAYERS, 0, out);
}

// Attach an empty, nonresident sequence before either lane starts.
// Sharing a bank never shares K/V, convolution history, streams or scratch.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_sequence_share_dense(ifn_small_cuda_sequence *child,
                                    ifn_small_cuda_sequence *owner) {
    if (!child || !owner || child->failed || owner->failed || child->dense || !owner->dense ||
        child->gpu != owner->gpu || child->first != owner->first || child->end != owner->end ||
        owner->dense->users >= 8 || owner->dense->failed)
        return cudaErrorInvalidValue;
    for (int i = child->first; i < child->end; ++i)
        if (child->next_attention[i] || owner->next_attention[i])
            return cudaErrorInvalidValue;
    child->dense = owner->dense;
    ++child->dense->users;
    return cudaSuccess;
}

// Only the long-prompt build allocates distinct slots beyond the local window.
#if defined(IFN_SMALL_LOOKUP_TARGET) || (defined(IFN_SMALL_DRAFT_2048) && defined(IFN_SMALL_LONG_PROMPT))
constexpr int ifn_small_rewind_limit = IFN_SMALL_VERIFY_CONTEXT;
extern "C" int ifn_small_cuda_verify_capacity(void) { return ifn_small_rewind_limit; }
#else
constexpr int ifn_small_rewind_limit = ifn_small_window;
#endif

// Check every layer before moving any cursor. Rejected rows are unreachable
// and overwritten on replay only while no live KV slot has been recycled.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_sequence_commit(ifn_small_cuda_sequence *s, int end, int keep) {
    if (!s || s->failed || (s->dense && s->dense->failed) || keep <= s->committed ||
        keep > end || end > ifn_small_rewind_limit || end - keep > ifn_small_history_slots - 3)
        return cudaErrorInvalidValue;
    for (int i = s->first; i < s->end; ++i)
        if (end > s->kv_capacity[i] || s->next_attention[i] != end ||
            s->next_conv[i][0] != end || s->next_conv[i][1] != end)
            return cudaErrorInvalidValue;
    for (int i = s->first; i < s->end; ++i)
        s->next_attention[i] = s->next_conv[i][0] = s->next_conv[i][1] = keep;
    s->committed = keep;
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_attention_post(ifn_small_cuda_sequence *s) {
    if (!s || s->failed || s->attention_post)
        return cudaErrorInvalidValue;
    for (int layer = s->first; layer < s->end; ++layer)
        if (s->next_attention[layer] || s->next_conv[layer][0])
            return cudaErrorInvalidValue;
    s->attention_post = true;
    return cudaSuccess;
}

#ifdef IFN_SMALL_PEER_GATE
// Qualification only. Reserve both visible GPUs (0 and 1) exclusively.
// Shared scratch on the opposite device. All exits restore the owner.
#ifdef IFN_SMALL_SUFFIX_GATE
#if !defined(IFN_SMALL_LOOKUP_TARGET) || !defined(IFN_SMALL_PACK_GATE)
#error "Temporal gate requires packed peer weights and the suffix verifier"
#endif
#ifdef IFN_SMALL_SUFFIX_QUAD_GATE
constexpr int ifn_small_gate_batch = 4;
#else
constexpr int ifn_small_gate_batch = 2;
#endif
#else
constexpr int ifn_small_gate_batch = 1;
#endif
static cudaError_t ifn_small_gate_start(ifn_small_dense_bank *bank, int layer,
                                         const uint8_t *const *w, const float *input, int count) {
    if (input && (count < 1 || count > ifn_small_gate_batch))
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(bank->gpu ^ 1));
    const auto status = [&] {
        auto &stream = bank->gate_stream;
        if (!stream) {
            IFN_SMALL_CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            IFN_SMALL_CUDA_TRY(cudaEventCreateWithFlags(&bank->gate_ready, cudaEventDisableTiming));
            IFN_SMALL_CUDA_TRY(cudaHostAlloc(&bank->gate_host, ifn_small_gate_batch * ifn_small_gate_rows * sizeof(float), cudaHostAllocPortable));
            IFN_SMALL_CUDA_TRY(cudaMalloc(&bank->gate_rows, ifn_small_gate_batch * (IFN_SMALL_WIDTH + ifn_small_gate_rows) * sizeof(float)));
        }
        auto &matrix = bank->gate_weights[layer];
        if (!matrix) {
            IFN_SMALL_CUDA_TRY(cudaMalloc(&matrix, ifn_small_gate_bytes));
            IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(matrix, w[4], ifn_small_matrix_bytes,
                                               cudaMemcpyHostToDevice, stream));
            if (ifn_small_pack_gate) {
                auto *relative = matrix + size_t(ifn_small_q) * IFN_SMALL_WIDTH;
                constexpr size_t sink = size_t(ifn_small_heads) * IFN_SMALL_WIDTH;
                constexpr size_t elements = sink * ifn_small_rel;
                IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(relative, w[3], 2 * elements, cudaMemcpyHostToDevice, stream));
                IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(relative + elements, w[5], 2 * sink, cudaMemcpyHostToDevice, stream));
            }
        }
        if (!input)
            return cudaStreamSynchronize(stream);
        auto *row = bank->gate_rows;
        auto *result = row + count * IFN_SMALL_WIDTH;
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(row, input, count * IFN_SMALL_WIDTH * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
        // Two temporal rows need [gate0, gate1, rel0, rel1, sink0, sink1].
        // Project the three contiguous matrix slices directly into that layout.
        // A scalar still uses one packed launch.
        const auto project = [&](int offset, int rows) {
            ifn_cuda::ifn_cuda_launch_bf16_linear(matrix + size_t(offset) * IFN_SMALL_WIDTH,
                                                  row, result + offset * count, count, rows,
                                                  IFN_SMALL_WIDTH, stream);
            return cudaGetLastError();
        };
        if (count == 1) {
            IFN_SMALL_CUDA_TRY(project(0, ifn_small_gate_rows));
        } else {
            IFN_SMALL_CUDA_TRY(project(0, ifn_small_q));
            IFN_SMALL_CUDA_TRY(project(ifn_small_q, ifn_small_heads * ifn_small_rel));
            IFN_SMALL_CUDA_TRY(project(ifn_small_gate_rows - ifn_small_heads, ifn_small_heads));
        }
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(bank->gate_host, result, count * ifn_small_gate_rows * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
        return cudaEventRecord(bank->gate_ready, stream);
    }();
    const auto restore = cudaSetDevice(bank->gpu);
    return status == cudaSuccess ? restore : status;
}
#endif

// A temporal chunk has one sequence and successive positions. A decode
// pair has two sequences and exactly one position per sequence. Each step
// synchronizes before the stage lock releases either lane to its next user.
static int ifn_small_attention_run(ifn_small_cuda_sequence *s, const uint8_t *const *w,
                                   const float *const *inputs, int layer, int position,
                                   float *output, int count, ifn_small_cuda_sequence *peer,
                                   int peer_position, bool device_rows = false,
                                   [[maybe_unused]] bool scalar = false) {
    const int steps = peer ? 1 : count;
    if (!s || s->failed || (s->dense && s->dense->failed) || !w || !inputs || !output ||
        layer < s->first || layer >= s->end || position < 0 ||
        count < 1 || count > IFN_SMALL_ATTENTION_ROWS || position > s->capacity - steps ||
        (steps > 1 && position > s->kv_capacity[layer] - steps) ||
        s->next_attention[layer] != position ||
        (s->attention_post && (!w[18] || s->next_conv[layer][0] != position)))
        return cudaErrorInvalidValue;
    if (peer && (peer == s || count != 2 || peer->failed || !s->dense || peer->dense != s->dense ||
                 peer_position < 0 || peer_position >= peer->capacity ||
                 peer->next_attention[layer] != peer_position || peer->attention_post != s->attention_post ||
                 (peer->attention_post && peer->next_conv[layer][0] != peer_position)))
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(s->gpu));
    auto *constants = s->dense && s->dense->constants ? s->dense : nullptr;
    const bool dynamic = w[12] != nullptr;
#ifdef IFN_SMALL_PEER_GATE
    const bool temporal_gate = (count == 2 || count == 4) && count <= ifn_small_gate_batch &&
                               !peer && !device_rows;
    const bool offload = (scalar || temporal_gate) && constants && constants->retained && s->gpu >= 0 && s->gpu < 2;
    bool pending = false;
    const bool packed = offload && ifn_small_pack_gate;
#else
    constexpr bool packed = false;
#endif
#ifdef IFN_SMALL_GROUP_STATE
    // Multi-row validation above guarantees contiguous KV slots. Paired
    // lanes each have their own cursor and never span the same allocation.
    const int group = peer ? 1 : count;
#else
    constexpr int group = 1;
#endif
    const size_t bytes = count * IFN_SMALL_WIDTH * sizeof(float);
    const int rel = ifn_small_heads * ifn_small_rel;
    float *input = s->scratch, *result = input + count * IFN_SMALL_WIDTH;
    float *query = result + count * IFN_SMALL_WIDTH, *gate = query + count * ifn_small_q;
    float *combined = gate + count * ifn_small_q, *relative = combined + count * ifn_small_q;
    // Put the packed scalar return immediately before relative and sink.
    // The combined attention row remains disjoint and is written later.
    if (ifn_small_pack_gate) {
        float *first = gate;
        gate = combined;
        combined = first;
    }
    float *sink = relative + count * rel, *projected = sink + count * ifn_small_heads;
    float *taps = projected + count * ifn_small_kv, *scores = taps + count * 32;
    auto sequence = [&](int row) { return row && peer ? peer : s; };
    auto cursor = [&](int row) { return row && peer ? peer_position : position + row; };
    // Keep absolute positions for convolution, dispatch thresholds and global
    // attention. Only local K/V addresses and relative queries are rebased.
    auto origin = [&]([[maybe_unused]] int row) {
#ifdef IFN_SMALL_LOCAL_KV
        return sequence(row)->kv_origin[layer];
#else
        return 0;
#endif
    };
    auto local = [&](int row) { return cursor(row) - origin(row); };
    auto bank = [&](int i, int row) {
        auto *state = sequence(row);
        int slots = state->kv_capacity[layer];
#ifdef IFN_SMALL_LOCAL_KV
        slots = ifn_small_local_slots(slots, dynamic);
#endif
        return state->kv + state->kv_offset[layer] + size_t(i) * slots * ifn_small_kv;
    };
    auto slot = [&](int i, int row) {
        return bank(i, row) + (local(row) % sequence(row)->kv_capacity[layer]) * ifn_small_kv;
    };
    const cudaError_t status = [&] {
#ifdef IFN_SMALL_LOCAL_KV
        if (dynamic != ((layer + 1) % IFN_SMALL_BLOCK == 0))
            return cudaErrorInvalidValue;
        // The preceding tile was synchronized before this call. On each lane
        // move both banks before projecting any new row on the owning stream.
        for (int row = 0; !dynamic && row < (peer ? 2 : 1); ++row) {
            const int next = ifn_small_local_origin(origin(row), cursor(row), steps);
            if (next != origin(row)) {
                const size_t offset = size_t(next - origin(row)) * ifn_small_kv;
                for (int i = 0; i < 2; ++i) {
                    float *base = bank(i, row);
                    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(base, base + offset,
                        ifn_small_window * ifn_small_kv * sizeof(float), cudaMemcpyDeviceToDevice, s->stream));
                }
                sequence(row)->kv_origin[layer] = next;
            }
        }
#endif
#ifdef IFN_SMALL_PEER_GATE
#ifndef IFN_SMALL_KEY_FIRST
        if (offload) {
            pending = true;
            IFN_SMALL_CUDA_TRY(ifn_small_gate_start(constants, layer, w, inputs[0], count));
        }
#endif
        if (!offload && constants && constants->retained && s->gpu >= 0 && s->gpu < 2 &&
            !constants->gate_weights[layer]) {
            IFN_SMALL_CUDA_TRY(ifn_small_gate_start(constants, layer, w, nullptr, 0));
        }
#endif
        // The input scratch stays read-only across K, V and Q. Most layers
        // supply the same rows for all three. Never reuse across calls.
        const auto upload = [&](int index) {
            return cudaMemcpyAsync(input, inputs[index], bytes,
                                   device_rows ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                                   s->stream);
        };
#ifdef IFN_SMALL_SHARED_QKV
        static_assert(ifn_small_q == 6144 && ifn_small_kv == 1024 && IFN_SMALL_WIDTH == 4608);
        const bool shared_qkv = packed && !dynamic && inputs[0] == inputs[1] && inputs[1] == inputs[2] &&
                                (count == 1 || count == 2 || count == 4) &&
                                constants->matrix[layer][0] && constants->matrix[layer][1] &&
                                constants->matrix[layer][2];
        if (shared_qkv) {
            IFN_SMALL_CUDA_TRY(upload(0));
            auto **m = constants->matrix[layer];
            // Result storage stays unused until after both convolutions.
            if (count == 1)
                ifn_small_qkv_rows<1><<<2048, 128, 0, s->stream>>>(m[0], m[1], m[2], input, query, projected, result);
            else if (count == 2)
                ifn_small_qkv_rows<2><<<2048, 128, 0, s->stream>>>(m[0], m[1], m[2], input, query, projected, result);
            else
                ifn_small_qkv_rows<4><<<2048, 128, 0, s->stream>>>(m[0], m[1], m[2], input, query, projected, result);
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
        }
#else
        constexpr bool shared_qkv = false;
#endif
        for (int i = 0; i < 2; ++i) {
            if (!shared_qkv) {
                if (i == 0 || inputs[2] != inputs[1])
                    IFN_SMALL_CUDA_TRY(upload(i + 1));
                IFN_SMALL_CUDA_TRY(ifn_small_device_bf16(s, w[i + 1], ifn_small_kv, input,
                                                         IFN_SMALL_WIDTH, projected, layer, i + 1, count));
            }
#ifdef IFN_SMALL_KEY_FIRST
            // The peer consumes the original query input, independent of K.
            // Hide its submission behind the first owner projection. The
            // existing event still gates the return and error drain.
            if (offload && i == 0) {
                pending = true;
                IFN_SMALL_CUDA_TRY(ifn_small_gate_start(constants, layer, w, inputs[0], count));
            }
#endif
            if (dynamic)
                IFN_SMALL_CUDA_TRY(ifn_small_device_bf16(s, w[12 + i], 32, input, IFN_SMALL_WIDTH,
                                                         taps, layer, 12 + i, count));
            auto *filter = s->matrix;
            IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(s->stream, constants, layer, 10 + i, w[10 + i],
                                                     8 * ifn_small_kv, filter));
            for (int row = 0; row < count; row += group) {
                float *history = sequence(row)->kv_conv +
                    (2 * (layer - s->first) + i) * ifn_small_history_slots * ifn_small_kv;
                ifn_small_state_conv<true><<<ifn_small_conv_grid(ifn_small_kv, group), 128, 0, s->stream>>>(
                    (shared_qkv && i == 1 ? result : projected) + row * ifn_small_kv, filter, dynamic ? taps + row * 32 : nullptr,
                    history, slot(i, row), ifn_small_kv, cursor(row), group);
                IFN_SMALL_CUDA_TRY(cudaGetLastError());
            }
        }
        for (int row = 0; row < count; row += group) {
            ifn_small_prepare_kv<<<group, ifn_small_kv_heads, 0, s->stream>>>(slot(0, row), slot(1, row));
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
        }
        if (!shared_qkv) {
            if (inputs[0] != inputs[2])
                IFN_SMALL_CUDA_TRY(upload(0));
            IFN_SMALL_CUDA_TRY(
                ifn_small_device_bf16(s, w[0], ifn_small_q, input, IFN_SMALL_WIDTH, query, layer, 0, count));
        }
        if (!packed) {
            IFN_SMALL_CUDA_TRY(ifn_small_device_bf16(s, w[3], ifn_small_heads * ifn_small_rel, input,
                                                     IFN_SMALL_WIDTH, relative, layer, 3, count));
        }
#ifdef IFN_SMALL_PEER_GATE
        if (offload) {
            IFN_SMALL_CUDA_TRY(cudaStreamWaitEvent(s->stream, constants->gate_ready, 0));
            pending = false;
            IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(gate, constants->gate_host, count * ifn_small_gate_rows * sizeof(float),
                                               cudaMemcpyHostToDevice, s->stream));
        } else
#endif
        {
            IFN_SMALL_CUDA_TRY(
                ifn_small_device_bf16(s, w[4], ifn_small_q, input, IFN_SMALL_WIDTH, gate, layer, 4, count));
        }
        if (!packed) {
            IFN_SMALL_CUDA_TRY(ifn_small_device_bf16(s, w[5], ifn_small_heads, input, IFN_SMALL_WIDTH,
                                                     sink, layer, 5, count));
        }
        auto *clip = s->clip, *bias = s->bias;
#ifdef IFN_SMALL_PAIR_VALUES
        // Only defer when both calls write a complete normalized score row.
        const bool pair_values = peer && position >= ifn_small_window - 1 &&
                                 peer_position >= ifn_small_window - 1;
#else
        [[maybe_unused]] constexpr bool pair_values = false;
#endif
        IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(s->stream, constants, layer, 7, w[7], 2 * ifn_small_q,
                                                 clip, w[8], 2 * ifn_small_heads * ifn_small_rel));
        IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(s->stream, constants, layer, 9, w[9],
                                                 2 * ifn_small_rel * ifn_small_window, bias));
#ifndef IFN_SMALL_SCALAR_ATTENTION
#ifdef IFN_SMALL_DECODE_TILE
        // Long-prompt history never wraps. A single query can use the
        // existing causal path too. Paired lanes have distinct KV banks.
        if (!peer) {
#else
        if (!peer && count > 1) {
#endif
#ifdef IFN_SMALL_FLASH_512
            const int tile = ifn_small_flash_tile(position, count, s->kv_capacity[layer]);
#else
            constexpr int tile = ifn_small_score_rows;
#endif
            for (int start = 0; start < count; start += tile) {
                const int left = count - start;
                const int n = left < tile ? left : tile;
                IFN_SMALL_CUDA_TRY(ifn_small_prompt_attention(
                    query + start * ifn_small_q, relative + start * rel, gate + start * ifn_small_q,
                    sink + start * ifn_small_heads, bank(0, 0), bank(1, 0), clip, bias,
                    s->kv_capacity[layer], local(0) + start, n, dynamic, scores,
                    combined + start * ifn_small_q, s->stream, false, origin(0)));
            }
        } else
#endif
        for (int row = 0; row < count; ++row) {
#ifdef IFN_SMALL_PAIR_TILE
            // The projections share weights, but the two query rows have
            // independent positions, capacities, KV and score storage.
            IFN_SMALL_CUDA_TRY(ifn_small_prompt_attention(
                query + row * ifn_small_q, relative + row * rel, gate + row * ifn_small_q,
                sink + row * ifn_small_heads, bank(0, row), bank(1, row), clip, bias,
                sequence(row)->kv_capacity[layer], local(row), 1, dynamic,
                sequence(row) == s ? scores : peer->scratch, combined + row * ifn_small_q, s->stream, pair_values, origin(row)));
#else
#ifdef IFN_SMALL_SCALAR_ATTENTION
            constexpr dim3 grid(1), block(ifn_small_heads);
#else
            constexpr dim3 grid(ifn_small_heads), block(ifn_small_head);
#endif
            ifn_small_attention_state<<<grid, block, 0, s->stream>>>(
                query + row * ifn_small_q, relative + row * rel, gate + row * ifn_small_q,
                sink + row * ifn_small_heads, bank(0, row), bank(1, row), clip, bias,
                sequence(row)->kv_capacity[layer], cursor(row), dynamic,
                sequence(row) == s ? scores : peer->scratch, combined + row * ifn_small_q);
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
#endif
        }
#ifdef IFN_SMALL_PAIR_VALUES
        if (pair_values) {
            ifn_small_pair_values<<<dim3(ifn_small_heads, ifn_small_head / 32, 2), dim3(32, 8), 0, s->stream>>>(
                {scores, bank(1, 0), s->kv_capacity[layer], local(0)},
                {peer->scratch, bank(1, 1), peer->kv_capacity[layer], local(1)}, gate, combined, dynamic);
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
        }
#endif
        IFN_SMALL_CUDA_TRY(ifn_small_device_bf16(s, w[6], IFN_SMALL_WIDTH, combined, ifn_small_q,
                                                 result, layer, 6, count));
        // The input scratch is dead after the last linear projection.
        // Keep the original result intact until its history tap is saved.
        if (s->attention_post) {
            auto *filter = s->matrix;
            IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(s->stream, constants, layer, 18, w[18],
                                                     8 * IFN_SMALL_WIDTH, filter));
            for (int row = 0; row < count; row += group) {
                auto *state = sequence(row);
                float *history = state->post_conv +
                    2 * (layer - state->first) * ifn_small_history_slots * IFN_SMALL_WIDTH;
                ifn_small_state_conv<true><<<ifn_small_conv_grid(IFN_SMALL_WIDTH, group), 128, 0, s->stream>>>(
                    result + row * IFN_SMALL_WIDTH, filter, nullptr, history,
                    input + row * IFN_SMALL_WIDTH, IFN_SMALL_WIDTH, cursor(row), group);
                IFN_SMALL_CUDA_TRY(cudaGetLastError());
            }
        }
        return cudaMemcpyAsync(output, s->attention_post ? input : result, bytes,
                               device_rows ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, s->stream);
    }();
#ifdef IFN_SMALL_PEER_GATE
    if (pending && constants->gate_stream)
        cudaStreamSynchronize(constants->gate_stream);  // Preserve the earlier error.
#endif
    const cudaError_t completion = cudaStreamSynchronize(s->stream);
    s->failed = status != cudaSuccess || completion != cudaSuccess;
    if (s->failed && s->dense)
        s->dense->failed = true;
    if (peer)
        peer->failed = s->failed;
    if (!s->failed) {
        s->next_attention[layer] += steps;
        if (s->attention_post)
            s->next_conv[layer][0] += steps;
        if (peer) {
            ++peer->next_attention[layer];
            if (peer->attention_post)
                ++peer->next_conv[layer][0];
        }
    }
    return status == cudaSuccess ? completion : status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_attention_rows(ifn_small_cuda_sequence *s, const uint8_t *const *w,
                              const float *const *inputs, int layer, int position, float *output,
                              int count) {
    return ifn_small_attention_run(s, w, inputs, layer, position, output, count, nullptr, 0);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_attention_device_rows(ifn_small_cuda_sequence *s, const uint8_t *const *w,
                                     const float *const *inputs, int layer, int position,
                                     float *output, int count) {
    return ifn_small_attention_run(s, w, inputs, layer, position, output, count, nullptr, 0, true);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_attention_pair(ifn_small_cuda_sequence *first, ifn_small_cuda_sequence *second,
                              const uint8_t *const *w, const float *const *inputs, int layer,
                              int position, int other, float *output) {
    if (!second)
        return cudaErrorInvalidValue;
    return ifn_small_attention_run(first, w, inputs, layer, position, output, 2, second, other);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_attention_step(ifn_small_cuda_sequence *s, const uint8_t *const *w,
                              const float *const *inputs, int layer, int position, float *output) {
    return ifn_small_attention_run(s, w, inputs, layer, position, output, 1, nullptr, 0, false, true);
}

// Attention and the first convolution have completed for this window.
// The stage owner discards the lane on any projection or completion error.
extern "C" __attribute__((visibility("default"))) cudaError_t
ifn_small_cuda_mlp_post(void *sequence, int gpu, int layer, int position, const uint8_t *taps,
                        int count, const float *source, float *output, cudaStream_t stream) {
    auto *s = static_cast<ifn_small_cuda_sequence *>(sequence);
    if (!s || s->failed || s->gpu != gpu || !stream || !source || !output || !taps ||
        layer < s->first || layer >= s->end || count < 1 || count > IFN_SMALL_PROMPT_ROWS ||
        position < 0 || position > s->capacity - count || s->next_attention[layer] != position + count ||
        s->next_conv[layer][0] != position + count || s->next_conv[layer][1] != position ||
        (s->dense && s->dense->failed))
        return cudaErrorInvalidValue;
    auto *filter = s->matrix;
    auto *constants = s->dense && s->dense->constants ? s->dense : nullptr;
    IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(stream, constants, layer, 21, taps,
                                             8 * IFN_SMALL_WIDTH, filter));
    auto *history = s->post_conv + (2 * (layer - s->first) + 1) * ifn_small_history_slots * IFN_SMALL_WIDTH;
#ifdef IFN_SMALL_GROUP_STATE
    const int group = count;
#else
    constexpr int group = 1;
#endif
    for (int i = 0; i < count; i += group) {
        ifn_small_state_conv<true><<<ifn_small_conv_grid(IFN_SMALL_WIDTH, group), 128, 0, stream>>>(
            source + i * IFN_SMALL_WIDTH, filter, nullptr, history, output + i * IFN_SMALL_WIDTH,
            IFN_SMALL_WIDTH, position + i, group);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
    }
    s->next_conv[layer][1] += count;
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_conv_step(ifn_small_cuda_sequence *s, const uint8_t *taps, const float *input,
                         int layer, int position, int branch, float *out) {
    if (!s || s->failed || (s->dense && s->dense->failed) || !taps || !input || !out || layer < s->first || layer >= s->end ||
        position < 0 || position >= s->capacity || branch < 0 || branch >= 2 ||
        (s->attention_post && branch == 0) || s->next_conv[layer][branch] != position)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(s->gpu));
    float *source = s->scratch, *result = source + IFN_SMALL_WIDTH;
    const cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(source, input, IFN_SMALL_WIDTH * sizeof(float),
                                           cudaMemcpyHostToDevice, s->stream));
        auto *filter = s->matrix;
        auto *constants = s->dense && s->dense->constants ? s->dense : nullptr;
        IFN_SMALL_CUDA_TRY(ifn_small_stage_bf16(s->stream, constants, layer, branch ? 21 : 18, taps,
                                                 8 * IFN_SMALL_WIDTH, filter));
        ifn_small_state_conv<<<(IFN_SMALL_WIDTH + 127) / 128, 128, 0, s->stream>>>(
            source, filter, nullptr,
            s->post_conv + (2 * (layer - s->first) + branch) * ifn_small_history_slots * IFN_SMALL_WIDTH, result,
            IFN_SMALL_WIDTH, position);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        return cudaMemcpyAsync(out, result, IFN_SMALL_WIDTH * sizeof(float), cudaMemcpyDeviceToHost,
                               s->stream);
    }();
    const cudaError_t completion = cudaStreamSynchronize(s->stream);
    s->failed = status != cudaSuccess || completion != cudaSuccess;
    if (s->failed && s->dense)
        s->dense->failed = true;
    if (!s->failed)
        ++s->next_conv[layer][branch];
    return status == cudaSuccess ? completion : status;
}

namespace {
struct ifn_small_peer_frame {
    int from, to;
    void *source = nullptr, *target = nullptr;
};
} // namespace

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_handoff_destroy(ifn_small_peer_frame *frame) {
    if (!frame)
        return cudaSuccess;
    cudaError_t result = cudaSuccess;
    for (int i = 0; i < 2; ++i) {
        void *buffer = i ? frame->target : frame->source;
        if (!buffer)
            continue;
        cudaError_t status = cudaSetDevice(i ? frame->to : frame->from);
        if (status == cudaSuccess)
            status = cudaFree(buffer);
        if (result == cudaSuccess)
            result = status;
    }
    delete frame;
    return result;
}

static int ifn_small_make_handoff(int from, int to, bool enable_peer, ifn_small_peer_frame **out) {
    *out = nullptr;
    int peer = 0;
    IFN_SMALL_CUDA_TRY(cudaDeviceCanAccessPeer(&peer, to, from));
    if (!peer)
        return cudaErrorPeerAccessUnsupported;
    auto *frame = new (std::nothrow) ifn_small_peer_frame{from, to};
    if (!frame)
        return cudaErrorMemoryAllocation;
    const cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaSetDevice(from));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&frame->source, sizeof(ifn_small_frame)));
        IFN_SMALL_CUDA_TRY(cudaSetDevice(to));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&frame->target, sizeof(ifn_small_frame)));
        if (!enable_peer)
            return cudaSuccess;
        const auto enabled = cudaDeviceEnablePeerAccess(from, 0);
        if (enabled == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            return cudaSuccess;
        }
        return enabled;
    }();
    if (status != cudaSuccess)
        ifn_small_cuda_handoff_destroy(frame);
    else
        *out = frame;
    return status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_handoff_create(int from, int to, ifn_small_peer_frame **out) {
    return ifn_small_make_handoff(from, to, true, out);
}

// Fresh probe process only. Leave device mappings alone and let CUDA
// choose the transfer path for the same cudaMemcpyPeer calls.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_handoff_unmapped(int from, int to, ifn_small_peer_frame **out) {
    return ifn_small_make_handoff(from, to, false, out);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_handoff_copy(ifn_small_peer_frame *frame, const void *input, void *output,
                            size_t bytes) {
    if (!frame || !input || !output || bytes > sizeof(ifn_small_frame))
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(frame->from));
    IFN_SMALL_CUDA_TRY(cudaMemcpy(frame->source, input, bytes, cudaMemcpyHostToDevice));
    IFN_SMALL_CUDA_TRY(cudaSetDevice(frame->to));
    IFN_SMALL_CUDA_TRY(cudaMemcpyPeer(frame->target, frame->to, frame->source, frame->from, bytes));
    return cudaMemcpy(output, frame->target, bytes, cudaMemcpyDeviceToHost);
}

// Diagnostic only. Exercise both directions without changing peer access.
// Seed the destination every time so a silently dropped copy also fails.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_handoff_probe(ifn_small_peer_frame *frame, int reverse, const void *input,
                             void *output, size_t bytes) {
    if (!frame || !input || !output || !bytes || bytes > sizeof(ifn_small_frame))
        return cudaErrorInvalidValue;
    const int from = reverse ? frame->to : frame->from;
    const int to = reverse ? frame->from : frame->to;
    auto *src = reverse ? frame->target : frame->source;
    auto *dst = reverse ? frame->source : frame->target;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(from));
    IFN_SMALL_CUDA_TRY(cudaMemcpy(src, input, bytes, cudaMemcpyHostToDevice));
    IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(nullptr));
    IFN_SMALL_CUDA_TRY(cudaSetDevice(to));
    IFN_SMALL_CUDA_TRY(cudaMemset(dst, 0xa5, bytes));
    IFN_SMALL_CUDA_TRY(cudaMemcpyPeerAsync(dst, to, src, from, bytes, nullptr));
    return cudaMemcpy(output, dst, bytes, cudaMemcpyDeviceToHost);
}
