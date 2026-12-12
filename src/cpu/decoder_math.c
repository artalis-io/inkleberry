/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "decoder.h"
#include "weight_decode.h"
#include <math.h>
#include <string.h>

ifn_status ifn_cpu_linear(ifn_cpu_bf16_dot_fn dot, const uint8_t *weights, size_t rows,
                          const float *input, size_t cols, float *out) {
    for (size_t row = 0; row < rows; ++row) {
        ifn_status status = dot(weights + row * cols * 2, cols * 2, input, cols, out + row);
        if (status)
            return status;
    }
    return IFN_OK;
}

float ifn_cpu_dot(const float *a, const float *b, size_t count) {
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i)
        sum += a[i] * b[i];
    return sum;
}

float ifn_cpu_sigmoid(float x) {
    float e = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

ifn_status ifn_cpu_moe(const ifn_cpu_profile *profile, const ifn_cpu_layer *layer,
                       const float *input, float *out) {
    float rank[IFN_INKLING_EXPERTS], raw[IFN_INKLING_EXPERTS];
    ifn_status status =
        ifn_cpu_linear(profile->bf16, layer->router, IFN_INKLING_EXPERTS, input, IFN_CPU_H, raw);
    if (status)
        return status;
    for (size_t i = 0; i < IFN_INKLING_EXPERTS; ++i) {
        float bias;
        status = ifn_cpu_decode_f32(layer->router_bias + 4 * i, &bias);
        if (status)
            return status;
        raw[i] = ifn_cpu_sigmoid(raw[i]);
        rank[i] = raw[i] + bias;
    }
    size_t chosen[8];
    float sum = 0.0f;
    for (size_t slot = 0; slot < 8; ++slot) {
        size_t best = 0;
        for (size_t i = 1; i < IFN_INKLING_EXPERTS; ++i)
            if (rank[i] > rank[best])
                best = i;
        chosen[slot] = best;
        rank[best] = -INFINITY;
        sum += raw[best];
    }
    float scale = 8.0f / (sum + 1e-20f);
    memset(out, 0, IFN_CPU_H * sizeof *out);
    for (size_t slot = 0; slot < 8; ++slot) {
        const size_t expert = chosen[slot];
        float activation[IFN_INKLING_INTERMEDIATE];
        for (size_t i = 0; i < IFN_INKLING_INTERMEDIATE; ++i) {
            float gate, up = 0.0f;
            /* The checkpoint stores adjacent gate/up rows per channel. */
            status = ifn_cpu_expert_dot_profile(profile->nvfp4, &layer->w13, expert, 2 * i, input,
                                                IFN_CPU_H, &gate);
            if (!status)
                status = ifn_cpu_expert_dot_profile(profile->nvfp4, &layer->w13, expert, 2 * i + 1,
                                                    input, IFN_CPU_H, &up);
            if (status)
                return status;
            activation[i] =
                (4.0f * tanhf(gate / 4.0f)) * ifn_cpu_sigmoid(gate) * (25.0f * tanhf(up / 25.0f));
        }
        float weight = raw[expert] * scale;
        for (size_t i = 0; i < IFN_CPU_H; ++i) {
            float down;
            status = ifn_cpu_expert_dot_profile(profile->nvfp4, &layer->w2, expert, i, activation,
                                                IFN_INKLING_INTERMEDIATE, &down);
            if (status)
                return status;
            out[i] += weight * down;
        }
    }
    return IFN_OK;
}

ifn_status ifn_cpu_depth(const uint8_t *query, const float *const *states, size_t count,
                         float *out) {
    /* At most four complete residual blocks and one partial block. */
    float normalized[5][IFN_CPU_H], scores[5], q[IFN_CPU_H];
    for (size_t d = 0; d < IFN_CPU_H; ++d) {
        ifn_status status = ifn_cpu_decode_f32(query + 4 * d, q + d);
        if (status)
            return status;
    }
    float max = -INFINITY;
    for (size_t i = 0; i < count; ++i) {
        ifn_status status = ifn_cpu_rmsnorm(states[i], NULL, IFN_CPU_H, normalized[i]);
        if (status)
            return status;
        scores[i] = ifn_cpu_dot(q, normalized[i], IFN_CPU_H) * (1.0f / 48.0f);
        max = fmaxf(max, scores[i]);
    }
    float total = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - max);
        total += scores[i];
    }
    for (size_t d = 0; d < IFN_CPU_H; ++d) {
        float value = 0.0f;
        for (size_t i = 0; i < count; ++i)
            value += (scores[i] / total) * normalized[i][d];
        out[d] = value;
    }
    return IFN_OK;
}

ifn_status ifn_cpu_control(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_controller *ctrl,
                           const uint8_t *query, const float *const previous[2], float *input) {
    float message[IFN_CPU_H], normalized[2 * IFN_CPU_H], projected[64];
    ifn_status status = ifn_cpu_depth(query, previous, 2, message);
    if (!status)
        status = ifn_cpu_rmsnorm(input, NULL, IFN_CPU_H, normalized);
    if (!status)
        status = ifn_cpu_rmsnorm(message, NULL, IFN_CPU_H, normalized + IFN_CPU_H);
    if (!status)
        status = ifn_cpu_linear(dot, ctrl->down, 64, normalized, 2 * IFN_CPU_H, projected);
    if (status)
        return status;
    for (size_t i = 0; i < IFN_CPU_H; ++i) {
        float forget, gain = 0.0f;
        status = dot(ctrl->forget + i * 128, 128, projected, 64, &forget);
        if (!status)
            status = dot(ctrl->gain + i * 128, 128, projected, 64, &gain);
        if (status)
            return status;
        input[i] = (1.0f - tanhf(forget)) * input[i] + tanhf(gain) * message[i];
    }
    return IFN_OK;
}
