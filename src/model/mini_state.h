/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_MINI_STATE_H
#define IFN_MINI_STATE_H
#include "mini_schedule.h"
#include "state_layout.h"
#include "ifn_engine.h"

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
/* Native Mini history. A repeated weight layer owns a new history at each
 * visit. Local storage includes the prefill tile beyond the rolling window. */
enum {
    IFN_MINI_LOCAL_CAPACITY = IFN_MINI_WINDOW + 256,
    IFN_MINI_KV_RING_BYTES = 16 * IFN_INKLING_KV * sizeof(float),
    IFN_MINI_RESIDUAL_RING_BYTES = 16 * IFN_INKLING_HIDDEN * sizeof(float),
    IFN_MINI_STATE_ALIGNMENT = 256
};

typedef struct {
    ifn_state_region k_cache, v_cache, k_scale, v_scale;
    ifn_state_region k_ring, v_ring, attn_ring, mlp_ring;
    int32_t capacity;
} ifn_mini_history;

static inline bool ifn_mini_cache_rows(unsigned format, size_t *data, size_t *scale) {
    switch (format) {
    case IFN_KV_BF16:
        *data = 2 * IFN_INKLING_KV;
        *scale = 0;
        return true;
    case IFN_KV_FP8:
        *data = IFN_INKLING_KV;
        *scale = 16;
        return true;
    case IFN_KV_Q4:
        *data = IFN_INKLING_KV / 2;
        *scale = 32;
        return true;
    default:
        return false;
    }
}

/* The draft has three caches and one separate residual ring. Optional scale
 * regions remain empty. Commit the cursor only after all fields fit. */
static inline bool ifn_mini_plan_cache(ifn_state_layout *layout, size_t capacity, unsigned format,
                                       ifn_mini_history *out) {
    size_t data, scale;
    ifn_state_layout next = *layout;
    ifn_mini_history h = {0};
    if (!capacity || capacity > INT32_MAX || !ifn_mini_cache_rows(format, &data, &scale) ||
        !ifn_state_append(&next, capacity, data, &h.k_cache) ||
        !ifn_state_append(&next, capacity, data, &h.v_cache) ||
        (scale && (!ifn_state_append(&next, capacity, scale, &h.k_scale) ||
                   !ifn_state_append(&next, capacity, scale, &h.v_scale))))
        return false;
    h.capacity = (int32_t)capacity;
    *layout = next;
    *out = h;
    return true;
}

static inline bool ifn_mini_plan_visit(ifn_state_layout *layout, ifn_mini_visit visit,
                                       size_t context, unsigned format, ifn_mini_history *out) {
    ifn_state_layout next = *layout;
    ifn_mini_history h;
    if (!ifn_mini_plan_cache(&next, visit.global ? context : IFN_MINI_LOCAL_CAPACITY,
                             visit.global ? format : IFN_KV_BF16, &h) ||
        !ifn_state_append(&next, 1, IFN_MINI_KV_RING_BYTES, &h.k_ring) ||
        !ifn_state_append(&next, 1, IFN_MINI_KV_RING_BYTES, &h.v_ring) ||
        !ifn_state_append(&next, 1, IFN_MINI_RESIDUAL_RING_BYTES, &h.attn_ring) ||
        !ifn_state_append(&next, 1, IFN_MINI_RESIDUAL_RING_BYTES, &h.mlp_ring))
        return false;
    *layout = next;
    *out = h;
    return true;
}

static inline bool ifn_mini_plan_draft(ifn_state_layout *layout, unsigned layer, size_t context,
                                       unsigned format, ifn_mini_history *out) {
    if (layer >= IFN_INKLING_MTP_LAYERS)
        return false;
    size_t capacity = layer == 1 ? (context > 524288 ? 65536 : context) : 1032;
    return ifn_mini_plan_cache(layout, capacity, layer == 1 ? format : IFN_KV_BF16, out);
}
#endif
#endif
