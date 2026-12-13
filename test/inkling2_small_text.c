/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/decoder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    IFN_SMALL_WIDTH = IFN_CPU_SMALL_HIDDEN,
    IFN_SMALL_LAYERS = 48,
    IFN_SMALL_BLOCK = 6,
    IFN_SMALL_BLOCKS = IFN_SMALL_LAYERS / IFN_SMALL_BLOCK,
    IFN_SMALL_VOCAB = IFN_INKLING_VOCAB,
    IFN_SMALL_CONTEXT = 4,
    IFN_SMALL_EXPERTS = 384,
    IFN_SMALL_TOP = 8,
    IFN_SMALL_LAYER_WEIGHTS = 24
};

ifn_status ifn_small_probe_route(const uint8_t *, const uint8_t *, const float *, float *, size_t *,
                                 float *);
ifn_status ifn_small_probe_expert(const ifn_cpu_expert_view *, const ifn_cpu_expert_view *,
                                  const float *, float *);

typedef struct {
    ifn_cpu_visit_state visits[IFN_SMALL_LAYERS];
    float keys[IFN_SMALL_LAYERS][IFN_SMALL_CONTEXT * IFN_INKLING_KV];
    float values[IFN_SMALL_LAYERS][IFN_SMALL_CONTEXT * IFN_INKLING_KV];
    float attn_conv[IFN_SMALL_LAYERS][3 * IFN_SMALL_WIDTH];
    float mlp_conv[IFN_SMALL_LAYERS][3 * IFN_SMALL_WIDTH];
    size_t position;
    bool failed;
} ifn_small_text_lane;

typedef struct {
    const uint8_t *embed_row, *embed_norm, *final_query, *final_norm, *unembed;
} ifn_small_text_weights;

typedef ifn_status (*ifn_small_load_layer_fn)(void *, size_t, const uint8_t **);
typedef ifn_status (*ifn_small_load_expert_fn)(void *, size_t, size_t, ifn_cpu_expert_view *);
typedef ifn_status (*ifn_small_observe_fn)(void *, const float *, const float *, const size_t *,
                                           const float *, size_t);

__attribute__((visibility("default"))) ifn_small_text_lane *ifn_small_text_create(void) {
    ifn_small_text_lane *lane = calloc(1, sizeof *lane);
    if (!lane)
        return NULL;
    for (size_t layer = 0; layer < IFN_SMALL_LAYERS; ++layer) {
        lane->visits[layer].keys = lane->keys[layer];
        lane->visits[layer].values = lane->values[layer];
        lane->visits[layer].capacity = IFN_SMALL_CONTEXT;
    }
    return lane;
}

__attribute__((visibility("default"))) void ifn_small_text_destroy(ifn_small_text_lane *lane) {
    free(lane);
}

static ifn_status ifn_small_depth(const uint8_t *query, const float *const *states, size_t count,
                                  float *out) {
    float normalized[IFN_SMALL_BLOCKS + 1][IFN_SMALL_WIDTH], scores[IFN_SMALL_BLOCKS + 1];
    float decoded[IFN_SMALL_WIDTH], peak = -INFINITY;
    for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i) {
        ifn_status status = ifn_cpu_decode_f32(query + 4 * i, decoded + i);
        if (status)
            return status;
    }
    for (size_t i = 0; i < count; ++i) {
        ifn_status status = ifn_cpu_rmsnorm(states[i], NULL, IFN_SMALL_WIDTH, normalized[i]);
        if (status)
            return status;
        scores[i] = ifn_cpu_dot(decoded, normalized[i], IFN_SMALL_WIDTH) / sqrtf(IFN_SMALL_WIDTH);
        peak = fmaxf(peak, scores[i]);
    }
    float total = 0;
    for (size_t i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - peak);
        total += scores[i];
    }
    memset(out, 0, IFN_SMALL_WIDTH * sizeof *out);
    for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < IFN_SMALL_WIDTH; ++j)
            out[j] += (scores[i] / total) * normalized[i][j];
    return IFN_OK;
}

static ifn_status ifn_small_layer_forward(ifn_small_text_lane *lane, size_t index,
                                          const uint8_t *const w[IFN_SMALL_LAYER_WEIGHTS],
                                          float *hidden, float blocks[][IFN_SMALL_WIDTH],
                                          ifn_small_load_expert_fn load_expert,
                                          ifn_small_observe_fn observe, void *ctx) {
    const ifn_cpu_layer layer = {
        .q = w[0],
        .k = w[1],
        .v = w[2],
        .relative = w[3],
        .gate = w[4],
        .sink = w[5],
        .o = w[6],
        .q_scale = w[7],
        .rel_scale = w[8],
        .bias_table = w[9],
        .key_taps = w[10],
        .value_taps = w[11],
        .key_dynamic = w[12],
        .value_dynamic = w[13],
        .attn_query = w[14],
        .norm = {w[15], w[16], w[17]},
        .attn_taps = w[18],
        .mlp_query = w[19],
        .mlp_norm = w[20],
        .mlp_taps = w[21],
        .router = w[22],
    };
    ifn_cpu_visit_state *history = &lane->visits[index];
    const size_t position = lane->position;
    size_t block_count = (index + IFN_SMALL_BLOCK - 1) / IFN_SMALL_BLOCK;
    const float *depth[IFN_SMALL_BLOCKS + 1], *inputs[3];
    for (size_t i = 0; i < block_count; ++i)
        depth[i] = blocks[i];
    depth[block_count] = hidden;
    float attention[3][IFN_SMALL_WIDTH], projected[IFN_SMALL_WIDTH], residual[IFN_SMALL_WIDTH];
    float scores[IFN_SMALL_CONTEXT];
    const size_t projections = layer.key_dynamic ? 3 : 1;
    for (size_t i = 0; i < projections; ++i) {
        ifn_status status = IFN_OK;
        if (layer.attn_query)
            status = ifn_small_depth(layer.attn_query + 4 * i * IFN_SMALL_WIDTH, depth,
                                     block_count + 1, attention[i]);
        else
            memcpy(attention[i], hidden, sizeof attention[i]);
        if (!status)
            status = ifn_cpu_rmsnorm(attention[i], layer.norm[i], IFN_SMALL_WIDTH, attention[i]);
        if (status)
            return status;
        inputs[i] = attention[i];
    }
    if (projections == 1)
        inputs[1] = inputs[2] = inputs[0];
    ifn_status status = ifn_cpu_small_attention(ifn_cpu_bf16_dot, &layer, history, position, inputs,
                                                scores, projected);
    if (!status)
        status = ifn_cpu_static_conv(layer.attn_taps, 8 * IFN_SMALL_WIDTH, lane->attn_conv[index],
                                     3 * IFN_SMALL_WIDTH, projected, IFN_SMALL_WIDTH, position,
                                     residual);
    if (status)
        return status;
    if (index % IFN_SMALL_BLOCK == 0) {
        memcpy(blocks[block_count], hidden, IFN_SMALL_WIDTH * sizeof *hidden);
        depth[block_count] = blocks[block_count];
        ++block_count;
    } else {
        for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
            residual[i] += hidden[i];
    }
    depth[block_count] = residual;
    float *mlp = attention[0];
    status = ifn_small_depth(layer.mlp_query, depth, block_count + 1, mlp);
    if (!status)
        status = ifn_cpu_rmsnorm(mlp, layer.mlp_norm, IFN_SMALL_WIDTH, mlp);
    if (status)
        return status;

    float router[IFN_SMALL_EXPERTS], route_weights[IFN_SMALL_TOP];
    size_t expert_ids[IFN_SMALL_TOP];
    status = ifn_small_probe_route(layer.router, w[23], mlp, router, expert_ids, route_weights);
    if (status)
        return status;
    memset(projected, 0, sizeof projected);
    for (size_t slot = 0; slot < IFN_SMALL_TOP; ++slot) {
        size_t first = slot;
        for (size_t i = slot + 1; i < IFN_SMALL_TOP; ++i)
            if (expert_ids[i] < expert_ids[first])
                first = i;
        size_t expert = expert_ids[first];
        expert_ids[first] = expert_ids[slot];
        expert_ids[slot] = expert;
        float weight = route_weights[first];
        route_weights[first] = route_weights[slot];
        route_weights[slot] = weight;
        ifn_cpu_expert_view views[2];
        status = load_expert(ctx, index, expert, views);
        float *result = attention[1];
        if (!status)
            status = ifn_small_probe_expert(views, views + 1, mlp, result);
        if (status)
            return status;
        for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
            projected[i] += result[i] * weight;
    }
    status = ifn_cpu_static_conv(layer.mlp_taps, 8 * IFN_SMALL_WIDTH, lane->mlp_conv[index],
                                 3 * IFN_SMALL_WIDTH, projected, IFN_SMALL_WIDTH, position, hidden);
    if (status)
        return status;
    for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
        hidden[i] += residual[i];
    return observe ? observe(ctx, hidden, router, expert_ids, route_weights, index) : IFN_OK;
}

/* This driver is intentionally limited to the four-token CPU qualification
 * fixture. The loader owns borrowed pointers until the next loader call. */
__attribute__((visibility("default"))) ifn_status ifn_small_text_step(
    ifn_small_text_lane *lane, const ifn_small_text_weights *text,
    ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
    ifn_small_observe_fn observe, void *ctx, float *embedding, float *final, float *logits) {
    if (!lane || !text || !load_layer || !load_expert || lane->failed)
        return IFN_INVALID_ARGUMENT;
    if (lane->position == IFN_SMALL_CONTEXT)
        return IFN_LIMIT;
    lane->failed = true;
    float hidden[IFN_SMALL_WIDTH], blocks[IFN_SMALL_BLOCKS][IFN_SMALL_WIDTH];
    for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i) {
        ifn_status status = ifn_cpu_decode_bf16(text->embed_row + 2 * i, hidden + i);
        if (status)
            return status;
    }
    ifn_status status = ifn_cpu_rmsnorm(hidden, text->embed_norm, IFN_SMALL_WIDTH, hidden);
    if (status)
        return status;
    if (embedding)
        memcpy(embedding, hidden, sizeof hidden);
    for (size_t index = 0; index < IFN_SMALL_LAYERS; ++index) {
        const uint8_t *weights[IFN_SMALL_LAYER_WEIGHTS];
        status = load_layer(ctx, index, weights);
        if (!status)
            status = ifn_small_layer_forward(lane, index, weights, hidden, blocks, load_expert,
                                             observe, ctx);
        if (status)
            return status;
    }
    if (logits) {
        const float *states[IFN_SMALL_BLOCKS + 1];
        for (size_t i = 0; i < IFN_SMALL_BLOCKS; ++i)
            states[i] = blocks[i];
        states[IFN_SMALL_BLOCKS] = hidden;
        status = ifn_small_depth(text->final_query, states, IFN_SMALL_BLOCKS + 1, final);
        if (!status)
            status = ifn_cpu_rmsnorm(final, text->final_norm, IFN_SMALL_WIDTH, final);
        if (!status)
            status = ifn_cpu_linear(ifn_cpu_bf16_dot, text->unembed, IFN_SMALL_VOCAB, final,
                                    IFN_SMALL_WIDTH, logits);
        if (status)
            return status;
        for (size_t i = 0; i < IFN_SMALL_VOCAB; ++i)
            logits[i] = 30.0f * tanhf(logits[i] / 30.0f);
    }
    ++lane->position;
    lane->failed = false;
    return IFN_OK;
}
