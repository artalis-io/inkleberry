/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "attention.h"
#include "weight_decode.h"
#include <math.h>
#include <string.h>

/* The shared loop assumes these dimensions. Scratch remains per entry point. */
_Static_assert(IFN_CPU_HEAD == IFN_SMALL_MODEL_HEAD && IFN_CPU_REL == IFN_SMALL_MODEL_REL &&
                   IFN_CPU_WINDOW == IFN_SMALL_MODEL_WINDOW && IFN_INKLING_KV == IFN_SMALL_MODEL_KV,
               "shared attention layout mismatch");

static ifn_status ifn_cpu_clip(float *x, const uint8_t *scales, size_t count, float threshold,
                               float multiplier) {
    for (size_t i = 0; scales && i < count; ++i) {
        float weight;
        ifn_status status = ifn_cpu_decode_bf16(scales + 2 * i, &weight);
        if (status)
            return status;
        x[i] *= weight;
    }
    float length = sqrtf(ifn_cpu_dot(x, x, count));
    if (!isfinite(length))
        return IFN_FORMAT;
    float scale = fminf(1.0f, threshold / (length + 1e-6f)) * multiplier;
    for (size_t i = 0; i < count; ++i)
        x[i] *= scale;
    return IFN_OK;
}

static ifn_status ifn_cpu_attention_reference_linear(void *context, const uint8_t *weights,
                                                     size_t rows, const float *input, size_t cols,
                                                     float *out) {
    const ifn_cpu_bf16_dot_fn *dot = context;
    return ifn_cpu_linear(*dot, weights, rows, input, cols, out);
}

static ifn_status ifn_cpu_dynamic_conv(ifn_cpu_attention_linear_fn linear, void *ctx,
                                       const uint8_t *taps, const uint8_t *project,
                                       const float *input, float *history, const float *values,
                                       size_t position, size_t hidden, float *out) {
    float dynamic[32];
    ifn_status status = linear(ctx, project, 32, input, hidden, dynamic);
    if (status)
        return status;
    const size_t width = IFN_INKLING_KV;
    for (size_t c = 0; c < width; ++c) {
        float sum = 0.0f;
        for (size_t lag = 0; lag < 4; ++lag) {
            float weight;
            status = ifn_cpu_decode_bf16(taps + 2 * (lag * width + c), &weight);
            if (status)
                return status;
            float value = !lag              ? values[c]
                          : position >= lag ? history[((position - lag) % 3) * width + c]
                                            : 0.0f;
            sum += (weight + dynamic[(c / IFN_CPU_HEAD) * 4 + lag]) * value;
        }
        out[c] = (sum + values[c]) / 3.0f;
    }
    memcpy(history + (position % 3) * width, values, width * sizeof *values);
    return IFN_OK;
}

static ifn_status ifn_cpu_make_kv(ifn_cpu_attention_linear_fn linear, void *ctx,
                                  const ifn_cpu_layer *layer, ifn_cpu_visit_state *state,
                                  size_t position, const float *const inputs[3], size_t hidden) {
    const size_t width = IFN_INKLING_KV;
    float projected[IFN_INKLING_KV];
    float *key = state->keys + (position % state->capacity) * width;
    float *value = state->values + (position % state->capacity) * width;
    const uint8_t *matrices[] = {layer->k, layer->v};
    const uint8_t *taps[] = {layer->key_taps, layer->value_taps};
    const uint8_t *dynamic[] = {layer->key_dynamic, layer->value_dynamic};
    float *histories[] = {state->key_conv, state->value_conv};
    float *dest[] = {key, value};
    for (size_t i = 0; i < 2; ++i) {
        ifn_status status = linear(ctx, matrices[i], width, inputs[i + 1], hidden, projected);
        if (status)
            return status;
        if (dynamic[i])
            status = ifn_cpu_dynamic_conv(linear, ctx, taps[i], dynamic[i], inputs[i + 1],
                                          histories[i], projected, position, hidden, dest[i]);
        else
            status = ifn_cpu_static_conv(taps[i], 8 * width, histories[i], 3 * width, projected,
                                         width, position, dest[i]);
        if (status)
            return status;
    }
    for (size_t i = 0; i < width; i += IFN_CPU_HEAD) {
        ifn_status status = ifn_cpu_clip(key + i, NULL, IFN_CPU_HEAD, 22.627416997969522f, 1.0f);
        if (!status)
            status = ifn_cpu_rmsnorm(value + i, NULL, IFN_CPU_HEAD, value + i);
        if (status)
            return status;
    }
    return IFN_OK;
}

/* The wrapper owns exactly its model's scratch, independent of other profiles. */
#define IFN_CPU_ATTENTION_FLOATS(heads) ((heads) * (2 * IFN_CPU_HEAD + IFN_CPU_REL + 1))

static ifn_status ifn_cpu_attention_geometry(ifn_cpu_attention_linear_fn linear, void *ctx,
                                             const ifn_cpu_layer *layer, ifn_cpu_visit_state *state,
                                             size_t position, const float *const inputs[3],
                                             float *scores, float *out, size_t hidden, size_t heads,
                                             float *scratch) {
    const size_t query_width = heads * IFN_CPU_HEAD, relative_width = heads * IFN_CPU_REL;
    float *query = scratch, *gate = query + query_width;
    float *relative = gate + query_width, *sink = relative + relative_width;
    ifn_status status = ifn_cpu_make_kv(linear, ctx, layer, state, position, inputs, hidden);
    if (!status)
        status = linear(ctx, layer->q, query_width, inputs[0], hidden, query);
    if (!status)
        status = linear(ctx, layer->relative, relative_width, inputs[0], hidden, relative);
    if (!status)
        status = linear(ctx, layer->gate, query_width, inputs[0], hidden, gate);
    if (!status)
        status = linear(ctx, layer->sink, heads, inputs[0], hidden, sink);
    if (status)
        return status;

    size_t count = position < state->capacity ? position + 1 : state->capacity;
    const size_t first = position + 1 - count;
    const float tau = layer->key_dynamic
                          ? 1.0f + 0.1f * logf(fmaxf((float)(position + 1) / 8192.0f, 1.0f))
                          : 1.0f;
    const size_t query_heads_per_kv = heads / (IFN_INKLING_KV / IFN_CPU_HEAD);
    for (size_t head = 0; head < heads; ++head) {
        float *q = query + head * IFN_CPU_HEAD, *rel = relative + head * IFN_CPU_REL;
        status = ifn_cpu_clip(q, layer->q_scale + 2 * head * IFN_CPU_HEAD, IFN_CPU_HEAD,
                              22.627416997969522f, tau);
        if (!status)
            status = ifn_cpu_clip(rel, layer->rel_scale + 2 * head * IFN_CPU_REL, IFN_CPU_REL, 8.0f,
                                  tau);
        if (status)
            return status;
        const size_t kv_head = (head / query_heads_per_kv) * IFN_CPU_HEAD;
        float max = sink[head];
        for (size_t i = 0; i < count; ++i) {
            size_t slot = (first + i) % state->capacity, distance = count - i - 1;
            const float *key = state->keys + slot * IFN_INKLING_KV + kv_head;
            float bias = 0.0f;
            for (size_t r = 0; distance < IFN_CPU_WINDOW && r < IFN_CPU_REL; ++r) {
                float weight;
                status = ifn_cpu_decode_bf16(
                    layer->bias_table + 2 * (r * IFN_CPU_WINDOW + distance), &weight);
                if (status)
                    return status;
                bias += weight * rel[r];
            }
            scores[i] = ifn_cpu_dot(q, key, IFN_CPU_HEAD) * 0.08838834764831845f + bias;
            max = fmaxf(max, scores[i]);
        }
        float total = expf(sink[head] - max);
        for (size_t i = 0; i < count; ++i) {
            scores[i] = expf(scores[i] - max);
            total += scores[i];
        }
        /* This head's query is dead once all its scores have been computed. */
        float *result = q;
        memset(result, 0, IFN_CPU_HEAD * sizeof *result);
        for (size_t i = 0; i < count; ++i) {
            size_t slot = (first + i) % state->capacity;
            const float *value = state->values + slot * IFN_INKLING_KV + kv_head;
            float weight = scores[i] / total;
            for (size_t d = 0; d < IFN_CPU_HEAD; ++d)
                result[d] += weight * value[d];
        }
        for (size_t d = 0; d < IFN_CPU_HEAD; ++d)
            result[d] *= ifn_cpu_sigmoid(gate[head * IFN_CPU_HEAD + d]);
    }
    return linear(ctx, layer->o, hidden, query, query_width, out);
}

ifn_status ifn_cpu_attention(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_layer *layer,
                             ifn_cpu_visit_state *state, size_t position,
                             const float *const inputs[3], float *scores, float *out) {
    float scratch[IFN_CPU_ATTENTION_FLOATS(IFN_CPU_HEADS)];
    return ifn_cpu_attention_geometry(ifn_cpu_attention_reference_linear, &dot, layer, state,
                                      position, inputs, scores, out, IFN_CPU_H, IFN_CPU_HEADS,
                                      scratch);
}

ifn_status ifn_cpu_small_attention(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_layer *layer,
                                   ifn_cpu_visit_state *state, size_t position,
                                   const float *const inputs[3], float *scores, float *out) {
    return ifn_cpu_small_attention_with_linear(ifn_cpu_attention_reference_linear, &dot, layer,
                                               state, position, inputs, scores, out);
}

ifn_status ifn_cpu_small_attention_with_linear(ifn_cpu_attention_linear_fn linear, void *ctx,
                                               const ifn_cpu_layer *layer,
                                               ifn_cpu_visit_state *state, size_t position,
                                               const float *const inputs[3], float *scores,
                                               float *out) {
    float scratch[IFN_CPU_ATTENTION_FLOATS(IFN_CPU_SMALL_HEADS)];
    return ifn_cpu_attention_geometry(linear, ctx, layer, state, position, inputs, scores, out,
                                      IFN_CPU_SMALL_HIDDEN, IFN_CPU_SMALL_HEADS, scratch);
}
