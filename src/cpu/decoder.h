/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_DECODER_H
#define IFN_CPU_DECODER_H
#include "forward.h"
#include "weights.h"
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

ifn_status ifn_cpu_linear(ifn_cpu_bf16_dot_fn dot, const uint8_t *, size_t rows, const float *,
                          size_t cols, float *);
float ifn_cpu_dot(const float *, const float *, size_t);
float ifn_cpu_sigmoid(float);
/* Each input row has already undergone gain-free RMS normalization. */
ifn_status ifn_cpu_depth_normalized(const uint8_t *, const float *const *, size_t, size_t, float,
                                    float *, float *, float *);
ifn_status ifn_cpu_depth(const uint8_t *, const float *const *, size_t, float *);
ifn_status ifn_cpu_control(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_controller *, const uint8_t *,
                           const float *const previous[2], float *);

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
void ifn_cpu_route_select(float *, size_t, size_t, size_t *);
ifn_status ifn_cpu_expert_project(ifn_cpu_nvfp4_fn, const ifn_cpu_expert_view *,
                                  const ifn_cpu_expert_view *, size_t, const float *, size_t,
                                  size_t, float *, float *);
ifn_status ifn_cpu_moe(const ifn_cpu_profile *, const ifn_cpu_layer *, const float *, float *,
                       float *);
#endif
