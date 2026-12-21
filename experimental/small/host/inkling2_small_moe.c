/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/decoder.h"
#include "cpu/weight_decode.h"

#define IFN_SMALL_EXPERTS IFN_SMALL_MODEL_EXPERTS
#define IFN_SMALL_HIDDEN IFN_SMALL_MODEL_HIDDEN
#define IFN_SMALL_INTERMEDIATE IFN_SMALL_MODEL_INTERMEDIATE
#define IFN_SMALL_TOP IFN_SMALL_MODEL_TOP

ifn_status ifn_small_probe_rank(const uint8_t *, const float *, size_t *, float *);

/* Qualification-only entry point. The caller supplies checkpoint-validated
 * extents and owns all storage for the duration of this call. */
__attribute__((visibility("default"))) ifn_status
ifn_small_probe_route(const uint8_t *router, const uint8_t *bias, const float *input, float *logits,
                      size_t *expert_ids, float *weights) {
    ifn_status status = ifn_cpu_linear(ifn_cpu_bf16_dot, router, IFN_SMALL_EXPERTS, input,
                                       IFN_SMALL_HIDDEN, logits);
    return status ? status : ifn_small_probe_rank(bias, logits, expert_ids, weights);
}

ifn_status ifn_small_probe_rank(const uint8_t *bias, const float *logits, size_t *expert_ids,
                                float *weights) {
    float scores[IFN_SMALL_EXPERTS], ranks[IFN_SMALL_EXPERTS];
    for (size_t i = 0; i < IFN_SMALL_EXPERTS; ++i) {
        float correction;
        ifn_status status = ifn_cpu_decode_f32(bias + 4 * i, &correction);
        if (status)
            return status;
        scores[i] = ifn_cpu_sigmoid(logits[i]);
        ranks[i] = scores[i] + correction;
    }
    ifn_cpu_route_select(ranks, IFN_SMALL_EXPERTS, IFN_SMALL_TOP, expert_ids);
    float total = 0.0f;
    for (size_t slot = 0; slot < IFN_SMALL_TOP; ++slot)
        total += scores[expert_ids[slot]];
    for (size_t slot = 0; slot < IFN_SMALL_TOP; ++slot)
        weights[slot] = (scores[expert_ids[slot]] / (total + 1e-20f)) * 8.0f;
    return IFN_OK;
}

__attribute__((visibility("default"))) ifn_status ifn_small_probe_expert(
    const ifn_cpu_expert_view *w13, const ifn_cpu_expert_view *w2, const float *input, float *out) {
    float activation[IFN_SMALL_INTERMEDIATE];
    return ifn_cpu_expert_project(ifn_cpu_decode_nvfp4, w13, w2, 0, input, IFN_SMALL_HIDDEN,
                                  IFN_SMALL_INTERMEDIATE, activation, out);
}
