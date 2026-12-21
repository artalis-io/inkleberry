/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_ATTENTION_H
#define IFN_CPU_ATTENTION_H
#include "operators.h"
#include "mini_geometry.h"
#include "small/geometry.h"

#define IFN_CPU_HEADS IFN_MINI_HEADS
#define IFN_CPU_HEAD IFN_MINI_HEAD
#define IFN_CPU_REL IFN_MINI_REL
#define IFN_CPU_WINDOW IFN_MINI_WINDOW
#define IFN_CPU_H IFN_INKLING_HIDDEN
#define IFN_CPU_SMALL_HIDDEN IFN_SMALL_MODEL_HIDDEN
#define IFN_CPU_SMALL_HEADS IFN_SMALL_MODEL_HEADS

typedef struct {
    const uint8_t *down, *forget, *gain;
} ifn_cpu_controller;

typedef struct {
    const uint8_t *q, *k, *v, *relative, *gate, *sink, *o;
    const uint8_t *norm[3], *mlp_norm, *q_scale, *rel_scale, *bias_table;
    const uint8_t *key_taps, *value_taps, *key_dynamic, *value_dynamic, *attn_taps, *mlp_taps;
    const uint8_t *attn_query, *mlp_query, *router, *router_bias;
    ifn_cpu_controller controllers[4];
    ifn_cpu_expert_view w13, w2;
} ifn_cpu_layer;

typedef struct {
    float *keys, *values;
    size_t capacity;
    float key_conv[3 * IFN_INKLING_KV], value_conv[3 * IFN_INKLING_KV];
    float attn_conv[3 * IFN_CPU_H], mlp_conv[3 * IFN_CPU_H];
} ifn_cpu_visit_state;

ifn_status ifn_cpu_attention(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_layer *, ifn_cpu_visit_state *,
                             size_t position, const float *const inputs[3], float *scores,
                             float *out);
/* Small qualification uses the same eight KV heads and history layout. */
typedef ifn_status (*ifn_cpu_attention_linear_fn)(void *, const uint8_t *, size_t, const float *,
                                                  size_t, float *);
ifn_status ifn_cpu_small_attention_with_linear(ifn_cpu_attention_linear_fn, void *,
                                               const ifn_cpu_layer *, ifn_cpu_visit_state *, size_t,
                                               const float *const[3], float *, float *);
ifn_status ifn_cpu_small_attention(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_layer *,
                                   ifn_cpu_visit_state *, size_t position,
                                   const float *const inputs[3], float *scores, float *out);
#endif
