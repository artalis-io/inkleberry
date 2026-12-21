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

ifn_status ifn_cpu_expert_project(ifn_cpu_nvfp4_fn dot, const ifn_cpu_expert_view *w13,
                                  const ifn_cpu_expert_view *w2, size_t expert, const float *input,
                                  size_t width, size_t intermediate, float *activation,
                                  float *out) {
    for (size_t i = 0; i < intermediate; ++i) {
        float gate, up;
        ifn_status status =
            ifn_cpu_expert_dot_profile(dot, w13, expert, 2 * i, input, width, &gate);
        if (status)
            return status;
        status = ifn_cpu_expert_dot_profile(dot, w13, expert, 2 * i + 1, input, width, &up);
        if (status)
            return status;
        activation[i] =
            (4.0f * tanhf(gate / 4.0f)) * ifn_cpu_sigmoid(gate) * (25.0f * tanhf(up / 25.0f));
    }
    for (size_t i = 0; i < width; ++i) {
        ifn_status status =
            ifn_cpu_expert_dot_profile(dot, w2, expert, i, activation, intermediate, out + i);
        if (status)
            return status;
    }
    return IFN_OK;
}

void ifn_cpu_route_select(float *rank, size_t experts, size_t count, size_t *chosen) {
    for (size_t slot = 0; slot < count; ++slot) {
        size_t best = 0;
        for (size_t i = 1; i < experts; ++i)
            if (rank[i] > rank[best])
                best = i;
        chosen[slot] = best;
        rank[best] = -INFINITY;
    }
}

ifn_status ifn_cpu_moe(const ifn_cpu_profile *profile, const ifn_cpu_layer *layer,
                       const float *input, float *projected, float *out) {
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
    ifn_cpu_route_select(rank, IFN_INKLING_EXPERTS, 8, chosen);
    float sum = 0.0f;
    for (size_t slot = 0; slot < 8; ++slot)
        sum += raw[chosen[slot]];
    float scale = 8.0f / (sum + 1e-20f);
    memset(out, 0, IFN_CPU_H * sizeof *out);
    float activation[IFN_INKLING_INTERMEDIATE];
    for (size_t slot = 0; slot < 8; ++slot) {
        const size_t expert = chosen[slot];
        status = ifn_cpu_expert_project(profile->nvfp4, &layer->w13, &layer->w2, expert, input,
                                        IFN_CPU_H, IFN_INKLING_INTERMEDIATE, activation, projected);
        if (status)
            return status;
        float weight = raw[expert] * scale;
        for (size_t i = 0; i < IFN_CPU_H; ++i)
            out[i] += weight * projected[i];
    }
    return IFN_OK;
}

ifn_status ifn_cpu_depth_normalized(const uint8_t *query, const float *const *states, size_t count,
                                    size_t width, float scale, float *scores, float *q, float *out) {
    for (size_t d = 0; d < width; ++d) {
        ifn_status status = ifn_cpu_decode_f32(query + 4 * d, q + d);
        if (status)
            return status;
    }
    float max = -INFINITY;
#ifdef IFN_CPU_DEPTH4
    /* Independent rows, same channel order. Used only by the dual-GPU host. */
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        float a = 0, b = 0, c = 0, e = 0;
        for (size_t d = 0; d < width; ++d) {
            a += q[d] * states[i][d];
            b += q[d] * states[i + 1][d];
            c += q[d] * states[i + 2][d];
            e += q[d] * states[i + 3][d];
        }
        scores[i] = a * scale;
        scores[i + 1] = b * scale;
        scores[i + 2] = c * scale;
        scores[i + 3] = e * scale;
    }
    for (; i < count; ++i)
        scores[i] = ifn_cpu_dot(q, states[i], width) * scale;
    for (i = 0; i < count; ++i)
        max = fmaxf(max, scores[i]);
#else
    for (size_t i = 0; i < count; ++i) {
        scores[i] = ifn_cpu_dot(q, states[i], width) * scale;
        max = fmaxf(max, scores[i]);
    }
#endif
    float total = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        scores[i] = expf(scores[i] - max);
        total += scores[i];
    }
    // Keep the accumulation order per channel, but divide once per row
    // and stream contiguous channels in the inner loop.
    memset(out, 0, width * sizeof *out);
    for (size_t i = 0; i < count; ++i) {
        const float weight = scores[i] / total;
        for (size_t d = 0; d < width; ++d)
            out[d] += weight * states[i][d];
    }
    return IFN_OK;
}

ifn_status ifn_cpu_depth(const uint8_t *query, const float *const *states, size_t count,
                         float *out) {
    float normalized[5 * IFN_CPU_H], scores[5], q[IFN_CPU_H];
    const float *rows[5];
    if (count > 5)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i) {
        rows[i] = normalized + i * IFN_CPU_H;
        ifn_status status = ifn_cpu_rmsnorm(states[i], NULL, IFN_CPU_H, normalized + i * IFN_CPU_H);
        if (status)
            return status;
    }
    return ifn_cpu_depth_normalized(query, rows, count, IFN_CPU_H, 1.0f / 48.0f, scores, q, out);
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
