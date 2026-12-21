/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "operators.h"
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

ifn_status ifn_cpu_route_sigmoid(const uint8_t *bias, const float *logits, size_t experts,
                                 size_t count, float *scores, float *ranks, size_t *chosen,
                                 float *sum) {
    if (!bias || !logits || !scores || !ranks || !chosen || !sum || !count || count > experts)
        return IFN_INVALID_ARGUMENT;
    if (experts > SIZE_MAX / 4 || count > SIZE_MAX / sizeof *chosen)
        return IFN_LIMIT;
    for (size_t i = 0; i < experts; ++i) {
        float correction;
        ifn_status status = ifn_cpu_decode_f32(bias + 4 * i, &correction);
        if (status)
            return status;
        scores[i] = ifn_cpu_sigmoid(logits[i]);
        ranks[i] = scores[i] + correction;
    }
    ifn_cpu_route_select(ranks, experts, count, chosen);
    float total = 0.0f;
    for (size_t slot = 0; slot < count; ++slot)
        total += scores[chosen[slot]];
    *sum = total;
    return IFN_OK;
}

ifn_status ifn_cpu_depth_normalized(const uint8_t *query, const float *const *states, size_t count,
                                    size_t width, float scale, float *scores, float *q,
                                    float *out) {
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

ifn_status ifn_cpu_rmsnorm(const float *input, const uint8_t *gain, size_t count, float *out) {
    if (!input || !out || !count || count > SIZE_MAX / 2)
        return IFN_INVALID_ARGUMENT;
    float squares = 0.0f;
    for (size_t i = 0; i < count; ++i)
        squares += input[i] * input[i];
    if (!isfinite(squares))
        return IFN_FORMAT;
    float scale = 1.0f / sqrtf(squares / (float)count + 1e-6f);
    for (size_t i = 0; i < count; ++i) {
        float weight = 1.0f;
        if (gain && ifn_cpu_decode_bf16(gain + 2 * i, &weight) != IFN_OK)
            return IFN_FORMAT;
        float value = (input[i] * scale) * weight;
        if (!isfinite(value))
            return IFN_FORMAT;
        out[i] = value;
    }
    return IFN_OK;
}

ifn_status ifn_cpu_static_conv(const uint8_t *taps, size_t tap_bytes, float *history,
                               size_t history_count, const float *input, size_t width,
                               size_t position, float *out) {
    if (!taps || !history || !input || !out || !width || width > SIZE_MAX / 8 ||
        tap_bytes != 8 * width || history_count < 3 * width)
        return IFN_INVALID_ARGUMENT;
    for (size_t c = 0; c < width; ++c) {
        float sum = 0.0f;
        for (size_t tap = 0; tap < 4; ++tap) {
            float weight;
            ifn_status status = ifn_cpu_decode_bf16(taps + 8 * c + 2 * tap, &weight);
            if (status)
                return status;
            size_t lag = 3 - tap;
            float value = !lag              ? input[c]
                          : position >= lag ? history[((position - lag) % 3) * width + c]
                                            : 0.0f;
            sum += weight * value;
        }
        float value = (sum + input[c]) * 0.44721359549995794f;
        if (!isfinite(value))
            return IFN_FORMAT;
        out[c] = value;
    }
    memcpy(history + (position % 3) * width, input, width * sizeof *input);
    return IFN_OK;
}
