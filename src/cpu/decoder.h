/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_DECODER_H
#define IFN_CPU_DECODER_H
#include "forward.h"
#include "attention.h"
#include "mini_geometry.h"

#define IFN_CPU_H IFN_INKLING_HIDDEN

typedef struct {
    const uint8_t *down, *forget, *gain;
} ifn_cpu_controller;

typedef struct {
    ifn_cpu_attention_weights attention;
    const uint8_t *norm[3], *mlp_norm, *attn_taps, *mlp_taps;
    const uint8_t *attn_query, *mlp_query, *router, *router_bias;
    ifn_cpu_controller controllers[4];
    ifn_cpu_expert_view w13, w2;
} ifn_cpu_layer;

ifn_status ifn_cpu_mini_attention(ifn_cpu_bf16_dot_fn, const ifn_cpu_attention_weights *,
                                  ifn_cpu_attention_state *, size_t, const float *const[3], float *,
                                  size_t, float *);

typedef enum { IFN_CPU_EXPERT_W13, IFN_CPU_EXPERT_W2 } ifn_cpu_expert_bank;

ifn_status ifn_cpu_expert_bind(const ifn_inkling_checkpoint *, unsigned layer, ifn_cpu_expert_bank,
                               ifn_cpu_expert_view *out);

typedef struct {
    ifn_cpu_text_weights text;
    ifn_cpu_layer layers[IFN_INKLING_LAYERS];
    const uint8_t *output_query, *cross, *cross_kv;
} ifn_cpu_model;

typedef struct ifn_cpu_lane ifn_cpu_lane;

/* The checkpoint outlives the model and all lanes. Callers serialize each
 * lane and keep its allocator live. A failed advance requires a lane reset. */
ifn_status ifn_cpu_model_bind(const ifn_inkling_checkpoint *, ifn_cpu_model *);
ifn_status ifn_cpu_lane_bytes(size_t capacity, size_t *);
ifn_status ifn_cpu_lane_create(const ifn_cpu_model *, size_t capacity, const ifn_options *,
                               const ifn_cpu_profile *, ifn_cpu_lane **);
void ifn_cpu_lane_destroy(ifn_cpu_lane *);
void ifn_cpu_lane_reset(ifn_cpu_lane *);
typedef bool (*ifn_cpu_cancel_fn)(void *);
ifn_status ifn_cpu_lane_advance(ifn_cpu_lane *, uint32_t token, float *logits);
ifn_status ifn_cpu_lane_advance_controlled(ifn_cpu_lane *, uint32_t token, float *logits,
                                           ifn_cpu_cancel_fn, void *);
ifn_status ifn_cpu_lane_prefill(ifn_cpu_lane *, const uint32_t *, size_t, float *last_logits);
ifn_status ifn_cpu_lane_batch_advance(ifn_cpu_lane *const lanes[2], const uint32_t tokens[2],
                                      float *const logits[2], ifn_status results[2]);

ifn_status ifn_cpu_depth(const uint8_t *, const float *const *, size_t, float *);
ifn_status ifn_cpu_control(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_controller *, const uint8_t *,
                           const float *const previous[2], float *);

ifn_status ifn_cpu_moe(const ifn_cpu_profile *, const ifn_cpu_layer *, const float *, float *,
                       float *);
#endif
