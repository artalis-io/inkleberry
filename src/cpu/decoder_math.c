/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "decoder.h"
#include "weight_decode.h"
#include <math.h>
#include <string.h>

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
