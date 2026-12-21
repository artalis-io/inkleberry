/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "decoder.h"
#include "mini_schedule.h"
#include "internal.h"
#include <math.h>
#include <string.h>

_Static_assert(IFN_CPU_HEAD == IFN_MINI_HEAD && IFN_CPU_REL == IFN_MINI_REL &&
                   IFN_CPU_WINDOW == IFN_MINI_WINDOW && IFN_CPU_KV == IFN_INKLING_KV &&
                   IFN_MINI_HEADS % IFN_CPU_KV_HEADS == 0,
               "Mini attention layout");

typedef struct {
    ifn_cpu_attention_state attention;
    float attn_conv[3 * IFN_CPU_H], mlp_conv[3 * IFN_CPU_H];
} ifn_cpu_visit_state;

ifn_status ifn_cpu_mini_attention(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_attention_weights *weights,
                                  ifn_cpu_attention_state *state, size_t position,
                                  const float *const inputs[3], float *scores, size_t score_count,
                                  float *out) {
    float scratch[IFN_CPU_ATTENTION_FLOATS(IFN_MINI_HEADS)];
    return ifn_cpu_attention_apply(ifn_cpu_attention_reference_linear, &dot, weights, state,
                                   position, inputs, out, IFN_CPU_H, IFN_MINI_HEADS, scores,
                                   score_count, scratch, sizeof scratch / sizeof *scratch);
}

struct ifn_cpu_lane {
    const ifn_cpu_model *model;
    const ifn_cpu_profile *profile;
    ifn_options allocator;
    size_t position, capacity;
    bool failed;
    ifn_cpu_visit_state visits[IFN_INKLING_VISITS];
    float *scores;
};

static size_t ifn_cpu_visit_capacity(unsigned visit, size_t capacity) {
    return ifn_mini_visit_at(visit).global || capacity < IFN_CPU_WINDOW ? capacity : IFN_CPU_WINDOW;
}

ifn_status ifn_cpu_lane_bytes(size_t capacity, size_t *out) {
    if (!capacity || !out)
        return IFN_INVALID_ARGUMENT;
    if (capacity > 1048576)
        return IFN_LIMIT;
    size_t floats = capacity;
    for (unsigned i = 0; i < IFN_INKLING_VISITS; ++i) {
        size_t count;
        if (!ifn_size_mul(ifn_cpu_visit_capacity(i, capacity), 2 * IFN_INKLING_KV, &count) ||
            !ifn_size_add(floats, count, &floats))
            return IFN_LIMIT;
    }
    size_t bytes;
    if (!ifn_size_mul(floats, sizeof(float), &bytes) ||
        !ifn_size_add(sizeof(ifn_cpu_lane), bytes, out))
        return IFN_LIMIT;
    return IFN_OK;
}

ifn_status ifn_cpu_lane_create(const ifn_cpu_model *model, size_t capacity,
                               const ifn_options *options, const ifn_cpu_profile *profile,
                               ifn_cpu_lane **out) {
    if (!model || !out || !profile)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    size_t bytes;
    ifn_status status = ifn_cpu_lane_bytes(capacity, &bytes);
    if (status)
        return status;
    ifn_options allocator;
    status = ifn_options_resolve(options, &allocator);
    if (status)
        return status;
    ifn_cpu_lane *lane = allocator.allocate(allocator.context, bytes);
    if (!lane)
        return IFN_OUT_OF_MEMORY;
    lane->model = model;
    lane->profile = profile;
    lane->allocator = allocator;
    lane->capacity = capacity;
    ifn_cpu_lane_reset(lane);
    lane->scores = (float *)(lane + 1);
    float *storage = lane->scores + capacity;
    for (unsigned i = 0; i < IFN_INKLING_VISITS; ++i) {
        ifn_cpu_attention_state *state = &lane->visits[i].attention;
        state->capacity = ifn_cpu_visit_capacity(i, capacity);
        state->keys = storage;
        state->values = storage + state->capacity * IFN_INKLING_KV;
        storage = state->values + state->capacity * IFN_INKLING_KV;
    }
    *out = lane;
    return IFN_OK;
}

void ifn_cpu_lane_destroy(ifn_cpu_lane *lane) {
    if (lane)
        lane->allocator.release(lane->allocator.context, lane);
}

void ifn_cpu_lane_reset(ifn_cpu_lane *lane) {
    if (lane) {
        /* Position masks all prior contents. Every read at the new position
         * follows a write in that visit. */
        lane->position = 0;
        lane->failed = false;
    }
}

typedef struct {
    float hidden[IFN_CPU_H], prelude[IFN_CPU_H];
    float blocks[4][IFN_CPU_H];
    float previous_boundary[IFN_CPU_H], previous_hidden[IFN_CPU_H];
    size_t block_count;
} ifn_cpu_residuals;

static ifn_status ifn_cpu_layer_advance(ifn_cpu_lane *lane, unsigned visit,
                                        ifn_cpu_residuals *state, ifn_mini_visit v) {
    unsigned index = v.layer;
    bool messages = v.pass != 0;
    const ifn_cpu_layer *layer = &lane->model->layers[index];
    ifn_cpu_visit_state *history = &lane->visits[visit];
    const float *depth[5];
    for (size_t i = 0; i < state->block_count; ++i)
        depth[i] = state->blocks[i];
    depth[state->block_count] = state->hidden;
    const float *previous[] = {state->previous_boundary, state->previous_hidden};
    const float *inputs[3];
    float projected[IFN_CPU_H], residual[IFN_CPU_H], attn[3][IFN_CPU_H];
    size_t distinct = layer->attention.key_dynamic || messages ? 3 : 1;
    size_t local = messages ? index - IFN_INKLING_LOOP_START : 0;
    for (size_t i = 0; i < distinct; ++i) {
        ifn_status status = IFN_OK;
        if (layer->attn_query)
            status = ifn_cpu_depth(layer->attn_query +
                                       (layer->attention.key_dynamic ? i * 4 * IFN_CPU_H : 0),
                                   depth, state->block_count + 1, attn[i]);
        else
            memcpy(attn[i], state->hidden, sizeof attn[i]);
        if (!status && messages) {
            const uint8_t *query =
                i == 0 ? lane->model->cross + 2 * local * 4 * IFN_CPU_H
                       : lane->model->cross_kv + (2 * local + i - 1) * 4 * IFN_CPU_H;
            status = ifn_cpu_control(lane->profile->bf16, &layer->controllers[i], query, previous,
                                     attn[i]);
        }
        if (!status)
            status = ifn_cpu_rmsnorm(attn[i], layer->norm[i], IFN_CPU_H, attn[i]);
        if (status)
            return status;
        inputs[i] = attn[i];
    }
    if (distinct == 1)
        inputs[1] = inputs[2] = inputs[0];
    ifn_status status =
        ifn_cpu_mini_attention(lane->profile->bf16, &layer->attention, &history->attention,
                               lane->position, inputs, lane->scores, lane->capacity, projected);
    if (!status)
        status = ifn_cpu_static_conv(layer->attn_taps, 8 * IFN_CPU_H, history->attn_conv,
                                     3 * IFN_CPU_H, projected, IFN_CPU_H, lane->position, residual);
    if (status)
        return status;
    if (IFN_MINI_BLOCK_START(index)) {
        memcpy(state->blocks[state->block_count], state->hidden, sizeof state->hidden);
        depth[state->block_count] = state->blocks[state->block_count];
        ++state->block_count;
    } else {
        for (size_t i = 0; i < IFN_CPU_H; ++i)
            residual[i] += state->hidden[i];
    }
    depth[state->block_count] = residual;
    status = ifn_cpu_depth(layer->mlp_query, depth, state->block_count + 1, attn[0]);
    if (!status && messages)
        status = ifn_cpu_control(lane->profile->bf16, &layer->controllers[3],
                                 lane->model->cross + (2 * local + 1) * 4 * IFN_CPU_H, previous,
                                 attn[0]);
    if (!status)
        status = ifn_cpu_rmsnorm(attn[0], layer->mlp_norm, IFN_CPU_H, attn[0]);
    /* Attention has consumed the K/V inputs. Reuse one row for each expert. */
    if (!status)
        status = ifn_cpu_moe(lane->profile, layer, attn[0], attn[1], projected);
    if (!status)
        status =
            ifn_cpu_static_conv(layer->mlp_taps, 8 * IFN_CPU_H, history->mlp_conv, 3 * IFN_CPU_H,
                                projected, IFN_CPU_H, lane->position, state->hidden);
    if (status)
        return status;
    for (size_t i = 0; i < IFN_CPU_H; ++i)
        state->hidden[i] += residual[i];
    return IFN_OK;
}

static ifn_status ifn_cpu_token_forward(ifn_cpu_lane *lane, uint32_t token, float *logits,
                                        ifn_cpu_cancel_fn cancelled, void *context) {
    ifn_cpu_residuals state;
    state.block_count = 0;
    ifn_status status = ifn_cpu_text_embed(&lane->model->text, token, state.hidden);
    for (unsigned visit = 0; !status && visit < IFN_INKLING_VISITS; ++visit) {
        if (cancelled && cancelled(context))
            return IFN_CANCELLED;
        ifn_mini_visit v = ifn_mini_visit_at(visit);
        if (visit == IFN_INKLING_LOOP_START) {
            memcpy(state.prelude, state.hidden, sizeof state.hidden);
        } else if (v.pass && v.layer == IFN_INKLING_LOOP_START) {
            /* The previous pass contributes its second completed block and
             * partial block. Both noninitial passes restart after layer 5. */
            memcpy(state.previous_boundary, state.blocks[2], sizeof state.hidden);
            memcpy(state.previous_hidden, state.hidden, sizeof state.hidden);
            memcpy(state.hidden, state.prelude, sizeof state.hidden);
            state.block_count = 1;
        }
        status = ifn_cpu_layer_advance(lane, visit, &state, v);
    }
    if (status)
        return status;
    if (cancelled && cancelled(context))
        return IFN_CANCELLED;
    if (!logits)
        return IFN_OK;
    const float *depth[] = {state.blocks[0], state.blocks[1], state.blocks[2], state.blocks[3],
                            state.hidden};
    float result[IFN_CPU_H], scratch[IFN_CPU_H];
    status = ifn_cpu_depth(lane->model->output_query, depth, 5, result);
    if (!status)
        status =
            ifn_cpu_text_readout(lane->profile->bf16, &lane->model->text, result, scratch, logits);
    if (!status) {
        for (size_t i = 0; i < IFN_INKLING_VOCAB; ++i)
            logits[i] = 30.0f * tanhf(logits[i] / 30.0f);
    }
    return status;
}

ifn_status ifn_cpu_lane_advance_controlled(ifn_cpu_lane *lane, uint32_t token, float *logits,
                                           ifn_cpu_cancel_fn cancelled, void *context) {
    if (!lane || token >= IFN_INKLING_VOCAB)
        return IFN_INVALID_ARGUMENT;
    if (lane->failed)
        return IFN_FORMAT;
    if (lane->position == lane->capacity)
        return IFN_LIMIT;
    if (cancelled && cancelled(context))
        return IFN_CANCELLED;
    ifn_status status = ifn_cpu_token_forward(lane, token, logits, cancelled, context);
    if (status)
        lane->failed = true;
    else
        ++lane->position;
    return status;
}

ifn_status ifn_cpu_lane_advance(ifn_cpu_lane *lane, uint32_t token, float *logits) {
    return ifn_cpu_lane_advance_controlled(lane, token, logits, NULL, NULL);
}

ifn_status ifn_cpu_lane_prefill(ifn_cpu_lane *lane, const uint32_t *tokens, size_t count,
                                float *last_logits) {
    if (!lane || !tokens || !count)
        return IFN_INVALID_ARGUMENT;
    if (lane->failed)
        return IFN_FORMAT;
    if (count > lane->capacity - lane->position)
        return IFN_LIMIT;
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] >= IFN_INKLING_VOCAB)
            return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i) {
        ifn_status status =
            ifn_cpu_lane_advance(lane, tokens[i], i + 1 == count ? last_logits : NULL);
        if (status)
            return status;
    }
    return IFN_OK;
}

ifn_status ifn_cpu_lane_batch_advance(ifn_cpu_lane *const lanes[2], const uint32_t tokens[2],
                                      float *const logits[2], ifn_status results[2]) {
    if (!lanes || !tokens || !logits || !results || (!lanes[0] && !lanes[1]) ||
        (lanes[0] && lanes[1] &&
         (lanes[0] == lanes[1] || lanes[0]->model != lanes[1]->model ||
          (logits[0] && logits[0] == logits[1]))))
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < 2; ++i)
        results[i] = lanes[i] ? ifn_cpu_lane_advance(lanes[i], tokens[i], logits[i]) : IFN_OK;
    return IFN_OK;
}
