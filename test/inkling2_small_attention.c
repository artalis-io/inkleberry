/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/small_attention.h"

__attribute__((visibility("default"))) ifn_status
ifn_small_probe_attention(const uint8_t *const weights[14], const float *q, const float *k,
                          const float *v, size_t count, float *keys, float *values, float *output) {
    if (!count || count > 4)
        return IFN_INVALID_ARGUMENT;
    ifn_cpu_attention_weights layer = {.q = weights[0],
                                       .k = weights[1],
                                       .v = weights[2],
                                       .relative = weights[3],
                                       .gate = weights[4],
                                       .sink = weights[5],
                                       .o = weights[6],
                                       .q_scale = weights[7],
                                       .rel_scale = weights[8],
                                       .bias_table = weights[9],
                                       .key_taps = weights[10],
                                       .value_taps = weights[11],
                                       .key_dynamic = weights[12],
                                       .value_dynamic = weights[13]};
    ifn_cpu_attention_state history = {.keys = keys, .values = values, .capacity = count};
    float scores[4];
    for (size_t position = 0; position < count; ++position) {
        size_t offset = position * IFN_SMALL_MODEL_HIDDEN;
        const float *inputs[] = {q + offset, k + offset, v + offset};
        ifn_status status = ifn_cpu_small_attention(ifn_cpu_bf16_dot, &layer, &history, position,
                                                    inputs, scores, 4, output + offset);
        if (status)
            return status;
    }
    return IFN_OK;
}
