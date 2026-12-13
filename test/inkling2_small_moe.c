/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/weights.h"

#include <math.h>

#define IFN_SMALL_EXPERTS 384
#define IFN_SMALL_HIDDEN 4608
#define IFN_SMALL_INTERMEDIATE 2304
#define IFN_SMALL_TOP 8

static float ifn_small_sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

/* Qualification-only entry point. The caller supplies checkpoint-validated
 * extents and owns all storage for the duration of this call. */
__attribute__((visibility("default"))) ifn_status
ifn_small_probe_route(const uint8_t *router, const uint8_t *bias, const float *input, float *logits,
                      size_t *expert_ids, float *weights) {
    float scores[IFN_SMALL_EXPERTS], ranks[IFN_SMALL_EXPERTS];
    for (size_t i = 0; i < IFN_SMALL_EXPERTS; ++i) {
        float correction;
        ifn_status status =
            ifn_cpu_bf16_dot(router + i * IFN_SMALL_HIDDEN * 2, IFN_SMALL_HIDDEN * 2, input,
                             IFN_SMALL_HIDDEN, logits + i);
        if (!status)
            status = ifn_cpu_decode_f32(bias + 4 * i, &correction);
        if (status)
            return status;
        scores[i] = ifn_small_sigmoid(logits[i]);
        ranks[i] = scores[i] + correction;
    }
    float total = 0.0f;
    for (size_t slot = 0; slot < IFN_SMALL_TOP; ++slot) {
        size_t best = 0;
        for (size_t i = 1; i < IFN_SMALL_EXPERTS; ++i)
            if (ranks[i] > ranks[best])
                best = i;
        ranks[best] = -INFINITY;
        total += scores[best];
        expert_ids[slot] = best;
    }
    for (size_t slot = 0; slot < IFN_SMALL_TOP; ++slot)
        weights[slot] = (scores[expert_ids[slot]] / (total + 1e-20f)) * 8.0f;
    return IFN_OK;
}

__attribute__((visibility("default"))) ifn_status ifn_small_probe_expert(
    const ifn_cpu_expert_view *w13, const ifn_cpu_expert_view *w2, const float *input, float *out) {
    float activation[IFN_SMALL_INTERMEDIATE];
    for (size_t i = 0; i < IFN_SMALL_INTERMEDIATE; ++i) {
        float gate, up;
        ifn_status status = ifn_cpu_expert_dot(w13, 0, 2 * i, input, IFN_SMALL_HIDDEN, &gate);
        if (!status)
            status = ifn_cpu_expert_dot(w13, 0, 2 * i + 1, input, IFN_SMALL_HIDDEN, &up);
        if (status)
            return status;
        activation[i] =
            (4.0f * tanhf(gate / 4.0f)) * ifn_small_sigmoid(gate) * (25.0f * tanhf(up / 25.0f));
    }
    for (size_t i = 0; i < IFN_SMALL_HIDDEN; ++i) {
        ifn_status status =
            ifn_cpu_expert_dot(w2, 0, i, activation, IFN_SMALL_INTERMEDIATE, out + i);
        if (status)
            return status;
    }
    return IFN_OK;
}
