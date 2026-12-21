/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_SMALL_ATTENTION_H
#define IFN_CPU_SMALL_ATTENTION_H
#include "attention.h"
#include "small/geometry.h"

_Static_assert(IFN_CPU_HEAD == IFN_SMALL_MODEL_HEAD && IFN_CPU_REL == IFN_SMALL_MODEL_REL &&
                   IFN_CPU_WINDOW == IFN_SMALL_MODEL_WINDOW && IFN_CPU_KV == IFN_SMALL_MODEL_KV &&
                   IFN_SMALL_MODEL_HEADS % IFN_CPU_KV_HEADS == 0,
               "Small attention layout");

static inline ifn_status ifn_cpu_small_attention_with_linear(
    ifn_cpu_attention_linear_fn linear, void *ctx, const ifn_cpu_attention_weights *weights,
    ifn_cpu_attention_state *state, size_t position, const float *const inputs[3], float *scores,
    size_t score_count, float *out) {
    float scratch[IFN_CPU_ATTENTION_FLOATS(IFN_SMALL_MODEL_HEADS)];
    return ifn_cpu_attention_apply(linear, ctx, weights, state, position, inputs, out,
                                   IFN_SMALL_MODEL_HIDDEN, IFN_SMALL_MODEL_HEADS, scores,
                                   score_count, scratch, sizeof scratch / sizeof *scratch);
}

static inline ifn_status ifn_cpu_small_attention(ifn_cpu_bf16_dot_fn dot,
                                                 const ifn_cpu_attention_weights *weights,
                                                 ifn_cpu_attention_state *state, size_t position,
                                                 const float *const inputs[3], float *scores,
                                                 size_t score_count, float *out) {
    return ifn_cpu_small_attention_with_linear(ifn_cpu_attention_reference_linear, &dot, weights,
                                               state, position, inputs, scores, score_count, out);
}
#endif
