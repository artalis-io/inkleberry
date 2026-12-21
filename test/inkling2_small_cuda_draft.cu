/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Short-context Small MTP qualification. Host supplies device addresses
 * into a verified checkpoint. All positions are committed target states. */
#include "../experimental/small/host/inkling2_small_handoff.h"
#include "kernels.hpp"
#include "kernels_common.cuh"
#include <cmath>
#include <math_constants.h>

namespace {
constexpr int ifn_h = IFN_SMALL_WIDTH, ifn_q = 6144, ifn_k = 1024, ifn_ff = 18432;
constexpr int ifn_rows = 8, ifn_rank = 256, ifn_vocab = ifn_cuda::IFN_CUDA_VOCAB_UNPADDED;
using ifn_weight = const __nv_bfloat16 *;

struct ifn_draft_layer {
    ifn_weight context_norm, input_norm, post_norm, q, k, v, o, q_norm, k_norm;
    ifn_weight ctx_k, ctx_v, ctx_k_norm, gate, up, down;
};

struct ifn_draft_model {
    ifn_draft_layer layers[5];
    ifn_weight mask, norm, mix_norm, token, rnn, rnn_bias, correction, correction_bias;
    ifn_weight embed_norm, head;
};

constexpr int ifn_context = IFN_SMALL_VERIFY_CONTEXT;
// Rotated keys and the MLP expansion have disjoint lifetimes.
constexpr int ifn_keys = (ifn_context + ifn_rows) * ifn_k;
constexpr int ifn_mlp = ifn_rows * ifn_ff;
struct ifn_draft_scratch {
    float taps[8 * ifn_context * ifn_h], alpha[6 * 8];
    float mixed[6][ifn_context * ifn_h], context[ifn_rows * ifn_h];
    float residual[ifn_rows * ifn_h], normalized[ifn_rows * ifn_h];
    float q[ifn_rows * ifn_q], k[(ifn_context + ifn_rows) * ifn_k], v[(ifn_context + ifn_rows) * ifn_k];
    float attended[ifn_rows * ifn_q], gate[ifn_mlp], up[ifn_keys > ifn_mlp ? ifn_keys : ifn_mlp];
    float features[2 * (ifn_rank + ifn_h)], projection[3 * ifn_rank], latent[ifn_rank];
    float delta[ifn_h], logits[ifn_vocab];
    int choice;
};

// Request-local projections of committed target taps. The suffix after
// positions holds the eight draft rows, overwritten on every proposal.
struct ifn_draft_history {
    float k[5][(ifn_context + ifn_rows) * ifn_k];
    float v[5][(ifn_context + ifn_rows) * ifn_k];
};

__global__ void ifn_draft_mix(ifn_draft_scratch *s, int start) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = start + blockIdx.y, mix = blockIdx.z;
    float x = 0;
    for (int i = 0; i < 8; ++i)
        x = fmaf(s->alpha[8 * mix + i], s->taps[(row * 8 + i) * ifn_h + channel], x);
    s->mixed[mix][row * ifn_h + channel] = x;
}

__global__ void ifn_draft_init(float *rows, ifn_weight mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    rows[ifn_h + i] = __bfloat162float(mask[i % ifn_h]);
}

__global__ void ifn_draft_rotate(float *rows, int start) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float angle = float(start + blockIdx.y) * powf(1e6f, -float(threadIdx.x) / 64);
    rows += blockIdx.y * gridDim.x * 128;
    const float a = rows[i], b = rows[i + 64];
    rows[i] = a * cosf(angle) - b * sinf(angle);
    rows[i + 64] = a * sinf(angle) + b * cosf(angle);
}

// Four warps share a query head. Keep each dot's warp reduction and
// both position-ordered sums identical to the single-warp reference.
__global__ void ifn_draft_attention(const float *q, const float *k, const float *v,
                                     int length, float *output) {
    const int d = threadIdx.x, row = blockIdx.x;
    const int lane = d % 32, group = (row % 48) / 6;
    __shared__ float scores[ifn_context + ifn_rows];
    for (int j = d / 32; j < length; j += 4) {
        float dot = 0;
        for (int i = lane; i < 128; i += 32)
            dot = fmaf(q[row * 128 + i], k[j * ifn_k + group * 128 + i], dot);
        const float total = ifn_cuda::ifn_cuda_warp_sum(dot);
        if (!lane)
            scores[j] = total * rsqrtf(128.0f);
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int j = 0; j < length; ++j)
        maximum = fmaxf(maximum, scores[j]);
    __syncthreads();
    for (int j = d; j < length; j += 128)
        scores[j] = expf(scores[j] - maximum);
    __syncthreads();
    float sum = 0;
    for (int j = 0; j < length; ++j)
        sum += scores[j];
    float value = 0;
    for (int j = 0; j < length; ++j)
        value = fmaf(scores[j] / sum, v[j * ifn_k + group * 128 + d], value);
    output[row * 128 + d] = value;
}

__global__ void ifn_draft_silu(float *gate, const float *up) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    gate[i] = gate[i] / (1 + expf(-gate[i])) * up[i];
}

__global__ void ifn_draft_input(float *features, ifn_weight token, const float *hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ifn_rank)
        features[ifn_rank + i] = __bfloat162float(token[i]);
    features[2 * ifn_rank + i] = hidden[i];
}

__global__ void ifn_draft_cell(float *state, const float *proj, ifn_weight bias, float *latent) {
    const int i = threadIdx.x;
    const float gate = 1 / (1 + expf(-(proj[i] + __bfloat162float(bias[i]))));
    const float update = tanhf(proj[ifn_rank + i] + __bfloat162float(bias[ifn_rank + i]));
    state[i] = gate * state[i] + (1 - gate) * update;
    latent[i] = tanhf(proj[2 * ifn_rank + i] + __bfloat162float(bias[2 * ifn_rank + i]));
}

__global__ void ifn_draft_correct(float *delta, ifn_weight bias, const float *hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    delta[i] = hidden[i] + (delta[i] + __bfloat162float(bias[i]));
}

void ifn_draft_norm(const float *input, ifn_weight weight, float *out, int rows, int width = ifn_h) {
    ifn_cuda::ifn_cuda_launch_rmsnorm(input, weight, out, rows, width, width, 1e-6f, nullptr);
}

void ifn_draft_linear(ifn_weight matrix, const float *x, float *y, int batch, int rows,
                      int cols = ifn_h, bool add = false) {
    ifn_cuda::ifn_cuda_linear_weight w{};
    w.kind = ifn_cuda::ifn_cuda_weight_kind::IFN_CUDA_BF16;
    w.rows = rows;
    w.cols = cols;
    w.data = const_cast<__nv_bfloat16 *>(matrix);
    ifn_cuda::ifn_cuda_launch_linear(w, x, y, batch, add, nullptr);
}

void ifn_draft_block(ifn_draft_scratch *s, const ifn_draft_layer &w, int layer, int positions,
                     ifn_draft_history *history, int start) {
    auto *keys = history ? history->k[layer] : s->k;
    auto *values = history ? history->v[layer] : s->v;
    // Existing linear kernels accept at most eight rows per launch.
    for (int first = start; first < positions; first += ifn_rows) {
        const int count = min(ifn_rows, positions - first);
        ifn_draft_norm(s->mixed[layer] + first * ifn_h, w.context_norm, s->context, count);
        ifn_draft_linear(w.ctx_k, s->context, keys + first * ifn_k, count, ifn_k);
        ifn_draft_linear(w.ctx_v, s->context, values + first * ifn_k, count, ifn_k);
    }
    ifn_draft_norm(s->residual, w.input_norm, s->normalized, ifn_rows);
    ifn_draft_linear(w.q, s->normalized, s->q, ifn_rows, ifn_q);
    ifn_draft_linear(w.k, s->normalized, keys + positions * ifn_k, ifn_rows, ifn_k);
    ifn_draft_linear(w.v, s->normalized, values + positions * ifn_k, ifn_rows, ifn_k);
    // RMSNorm uses distinct input and output buffers.
    ifn_draft_norm(s->q, w.q_norm, s->attended, ifn_rows * 48, 128);
    ifn_draft_norm(keys, w.ctx_k_norm, s->up, positions * 8, 128);
    ifn_draft_norm(keys + positions * ifn_k, w.k_norm, s->up + positions * ifn_k,
                   ifn_rows * 8, 128);
    ifn_draft_rotate<<<dim3(48, ifn_rows), 64>>>(s->attended, positions);
    ifn_draft_rotate<<<dim3(8, positions + ifn_rows), 64>>>(s->up, 0);
    ifn_draft_attention<<<ifn_rows * 48, 128>>>(s->attended, s->up, values, positions + ifn_rows, s->q);
    ifn_draft_linear(w.o, s->q, s->residual, ifn_rows, ifn_h, ifn_q, true);
    ifn_draft_norm(s->residual, w.post_norm, s->normalized, ifn_rows);
    ifn_draft_linear(w.gate, s->normalized, s->gate, ifn_rows, ifn_ff);
    ifn_draft_linear(w.up, s->normalized, s->up, ifn_rows, ifn_ff);
    ifn_draft_silu<<<ifn_rows * ifn_ff / 256, 256>>>(s->gate, s->up);
    ifn_draft_linear(w.down, s->gate, s->residual, ifn_rows, ifn_h, ifn_ff, true);
}
// A single prefix token needs only the first maximum. Give every
// nonfinite score priority over all finite values so the host can fail
// exactly as it does when inspecting the entire vocabulary.
__global__ void ifn_draft_pick(const float *scores, int *choice) {
    __shared__ float maxima[32];
    __shared__ int indices[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float best = -CUDART_INF_F;
    int index = ifn_vocab;
    for (int i = threadIdx.x; i < ifn_vocab; i += blockDim.x) {
        const float value = isfinite(scores[i]) ? scores[i] : CUDART_INF_F;
        if (value > best) {
            best = value;
            index = i;
        }
    }
    const float top = ifn_cuda::ifn_cuda_warp_max(best);
    const int first = __reduce_min_sync(0xffffffffu, best == top ? index : ifn_vocab);
    if (!lane) {
        maxima[warp] = top;
        indices[warp] = first;
    }
    __syncthreads();
    if (!warp) {
        const float value = maxima[lane];
        const float high = ifn_cuda::ifn_cuda_warp_max(value);
        const int id = __reduce_min_sync(0xffffffffu, high == value ? indices[lane] : ifn_vocab);
        if (!lane)
            *choice = isfinite(high) ? id : -1;
    }
}

// Standalone qualification. Observations are optional only for one
// token from the cached verifier, never for a reference capture.
static int ifn_draft_run(const ifn_draft_model *model, int positions, const float *taps,
                         const float *alpha, const float *embedding, int anchor, float *layers,
                         float *logits, int *tokens, int count, ifn_draft_history **cache, int start,
                         bool token_only) {
    // Reuse only full tiles. A partial tile may change its reduction
    // geometry as more rows arrive, so always project it again.
    if (start < 0 || start >= positions || start % ifn_rows || (start && (!cache || !*cache)))
        return cudaErrorInvalidValue;
    if (count < 1 || count >= ifn_rows || !model || !taps || !alpha || !embedding || !tokens ||
        (token_only ? count != 1 || !cache : !layers || !logits) ||
        positions < 1 || positions > ifn_context || anchor < 0 || anchor >= ifn_vocab)
        return cudaErrorInvalidValue;
    // A preceding target step can leave another GPU current.
    cudaPointerAttributes attributes{};
    cudaError_t selected = cudaPointerGetAttributes(&attributes, model->head);
    if (selected != cudaSuccess || attributes.type != cudaMemoryTypeDevice)
        return cudaErrorInvalidValue;
    selected = cudaSetDevice(attributes.device);
    if (selected != cudaSuccess)
        return selected;
    if (cache && !*cache) {
        const auto status = cudaMalloc(cache, sizeof(ifn_draft_history));
        if (status != cudaSuccess) return status;
    }
    ifn_draft_scratch *s = nullptr;
    cudaError_t result = cudaMalloc(&s, sizeof(*s));
    if (result != cudaSuccess)
        return result;
    const auto &w = *model;
    constexpr size_t row = ifn_h * sizeof(float);
#define IFN_DRAFT_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return e; } while (0)
    result = [&]() -> cudaError_t {
        IFN_DRAFT_CHECK(cudaMemcpy(s->alpha, alpha, sizeof(s->alpha), cudaMemcpyHostToDevice));
        IFN_DRAFT_CHECK(cudaMemcpy(s->taps + start * 8 * ifn_h, taps + start * 8 * ifn_h,
                                   (positions - start) * 8 * row, cudaMemcpyHostToDevice));
        IFN_DRAFT_CHECK(cudaMemcpy(s->delta, embedding, row, cudaMemcpyHostToDevice));
        ifn_draft_mix<<<dim3(ifn_h / 256, positions - start, 6), 256>>>(s, start);
        ifn_draft_norm(s->delta, w.embed_norm, s->residual, 1);
        ifn_draft_init<<<7 * ifn_h / 256, 256>>>(s->residual, w.mask);
        for (int layer = 0; layer < 5; ++layer) {
            ifn_draft_block(s, w.layers[layer], layer, positions, cache ? *cache : nullptr, start);
            IFN_DRAFT_CHECK(cudaGetLastError());
            if (!token_only)
                IFN_DRAFT_CHECK(cudaMemcpy(layers + layer * ifn_rows * ifn_h, s->residual,
                                           sizeof(s->residual), cudaMemcpyDeviceToHost));
        }
        ifn_draft_norm(s->residual, w.norm, s->normalized, ifn_rows);
        IFN_DRAFT_CHECK(cudaMemset(s->features, 0, ifn_rank * sizeof(float)));
        ifn_draft_norm(s->mixed[5] + (positions - 1) * ifn_h, w.mix_norm,
                       s->features + 2 * ifn_rank + ifn_h, 1);
        int previous = anchor;
        // The transformer attends across all rows. Only the recurrent
        // correction and vocabulary head have a causal, prefix-only dependency.
        for (int step = 0; step < count; ++step) {
            auto *hidden = s->normalized + (step + 1) * ifn_h;
            ifn_draft_input<<<ifn_h / 256, 256>>>(s->features, w.token + previous * ifn_rank, hidden);
            ifn_draft_linear(w.rnn, s->features, s->projection, 1, 3 * ifn_rank, 2 * (ifn_rank + ifn_h));
            ifn_draft_cell<<<1, ifn_rank>>>(s->features, s->projection, w.rnn_bias, s->latent);
            ifn_draft_linear(w.correction, s->latent, s->delta, 1, ifn_h, ifn_rank);
            ifn_draft_correct<<<ifn_h / 256, 256>>>(s->delta, w.correction_bias, hidden);
            ifn_draft_linear(w.head, s->delta, s->logits, 1, ifn_vocab);
            IFN_DRAFT_CHECK(cudaGetLastError());
            if (token_only) {
                ifn_draft_pick<<<1, 1024>>>(s->logits, &s->choice);
                IFN_DRAFT_CHECK(cudaGetLastError());
                IFN_DRAFT_CHECK(cudaMemcpy(tokens, &s->choice, sizeof(int), cudaMemcpyDeviceToHost));
                return tokens[0] >= 0 && tokens[0] < ifn_vocab ? cudaSuccess : cudaErrorInvalidValue;
            }
            float *scores = logits + step * ifn_vocab;
            IFN_DRAFT_CHECK(cudaMemcpy(scores, s->logits, sizeof(s->logits), cudaMemcpyDeviceToHost));
            previous = 0;
            for (int i = 0; i < ifn_vocab; ++i) {
                if (!std::isfinite(scores[i]))
                    return cudaErrorInvalidValue;
                if (scores[i] > scores[previous])
                    previous = i;
            }
            tokens[step] = previous;
        }
        return cudaSuccess;
    }();
#undef IFN_DRAFT_CHECK
    const cudaError_t cleanup = cudaFree(s);
    return result == cudaSuccess ? cleanup : result;
}

} // namespace

extern "C" __attribute__((visibility("default"))) int
ifn_small_draft_step(const ifn_draft_model *model, int positions, const float *taps,
                     const float *alpha, const float *embedding, int anchor, float *layers,
                     float *logits, int *tokens, int count, ifn_draft_history **cache, int start) {
    return ifn_draft_run(model, positions, taps, alpha, embedding, anchor, layers,
                         logits, tokens, count, cache, start, false);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_draft_token(const ifn_draft_model *model, int positions, const float *taps,
                      const float *alpha, const float *embedding, int anchor,
                      int *token, ifn_draft_history **cache, int start) {
    return ifn_draft_run(model, positions, taps, alpha, embedding, anchor, nullptr,
                         nullptr, token, 1, cache, start, true);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_draft_prefix(const ifn_draft_model *model, int positions, const float *taps,
                         const float *alpha, const float *embedding, int anchor, float *layers,
                         float *logits, int *tokens, int count) {
    return ifn_small_draft_step(model, positions, taps, alpha, embedding, anchor, layers,
                                logits, tokens, count, nullptr, 0);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_draft_capture(const ifn_draft_model *model, int positions, const float *taps,
                         const float *alpha, const float *embedding, int anchor, float *layers,
                         float *logits, int *tokens) {
    return ifn_small_draft_prefix(model, positions, taps, alpha, embedding, anchor, layers,
                                  logits, tokens, ifn_rows - 1);
}

extern "C" __attribute__((visibility("default"))) int ifn_small_draft_capacity() { return ifn_context; }
