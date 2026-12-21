/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_ATTENTION_H
#define IFN_CPU_ATTENTION_H
#include "operators.h"

/* This kernel specializes eight KV heads and four convolution taps.
 * Each caller checks its model against this layout at compile time. */
#define IFN_CPU_HEAD 128
#define IFN_CPU_REL 16
#define IFN_CPU_WINDOW 1024
#define IFN_CPU_KV_HEADS 8
#define IFN_CPU_KV (IFN_CPU_KV_HEADS * IFN_CPU_HEAD)
#define IFN_CPU_ATTENTION_FLOATS(heads) ((heads) * (2 * IFN_CPU_HEAD + IFN_CPU_REL + 1))

typedef struct {
    const uint8_t *q, *k, *v, *relative, *gate, *sink, *o;
    const uint8_t *q_scale, *rel_scale, *bias_table;
    const uint8_t *key_taps, *value_taps, *key_dynamic, *value_dynamic;
} ifn_cpu_attention_weights;

typedef struct {
    float *keys, *values;
    size_t capacity;
    float key_conv[3 * IFN_CPU_KV], value_conv[3 * IFN_CPU_KV];
} ifn_cpu_attention_state;

typedef ifn_status (*ifn_cpu_attention_linear_fn)(void *, const uint8_t *, size_t, const float *,
                                                  size_t, float *);
ifn_status ifn_cpu_attention_reference_linear(void *, const uint8_t *, size_t, const float *,
                                              size_t, float *);

/* Inputs and output have hidden elements each. Weight extents are validated
 * by the binder. One visit owns capacity * IFN_CPU_KV keys and values each.
 * Scores and scratch are disjoint caller storage, measured in floats. Reset
 * the visit before reuse after any projection or numerical failure. */
ifn_status ifn_cpu_attention_apply(ifn_cpu_attention_linear_fn, void *,
                                   const ifn_cpu_attention_weights *, ifn_cpu_attention_state *,
                                   size_t position, const float *const inputs[3], float *out,
                                   size_t hidden, size_t heads, float *scores, size_t score_count,
                                   float *scratch, size_t scratch_count);
#endif
