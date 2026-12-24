/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_BATCH_ACTIVATION_H
#define IFN_ENGINE_BATCH_ACTIVATION_H
#include "batch_history.h"
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
#ifndef IFN_BATCH_LANES
#define IFN_BATCH_LANES 2
#endif
#if IFN_BATCH_LANES == 2
#define IFN_BATCH_PROFILE "grouped-mma-v1-experimental"
#elif IFN_BATCH_LANES == 4
#define IFN_BATCH_PROFILE "grouped-mma-width4-v1-experimental"
#else
#define IFN_BATCH_PROFILE "grouped-mma-width8-v1-experimental"
#endif
#if IFN_BATCH_LANES != 2 && IFN_BATCH_LANES != 4 && IFN_BATCH_LANES != 8
#error "Qualification supports fixed widths 2, 4 and 8 only"
#endif

/* Conservative first prototype: private existing decode workspace, including
 * all scratch, rather than guessing which values survive a phase boundary.
 * Prefill workspace, weights, stream, graphs and host atomics remain shared. */
// clang-format off
#define IFN_BATCH2_ACTIVATIONS(X) \
    X(split_buf, 2050000 * 4, 1) \
    X(d_pos, 4, 1) \
    X(d_tokens, 8 * 4, 8) \
    X(d_next_tokens, 8 * 4, 8) \
    X(hidden, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(prelude, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(partial, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(blocks, 8 * 4 * IFN_INKLING_HIDDEN * 4, 8) \
    X(saved, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(prior_last, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(qrgs, 8 * 6552 * 4, 8) \
    X(k_proj, 8 * IFN_INKLING_KV * 4, 8) \
    X(v_proj, 8 * IFN_INKLING_KV * 4, 8) \
    X(attn_gated, 8 * IFN_INKLING_QUERY * 4, 8) \
    X(attn_gated_h, 8 * IFN_INKLING_QUERY * 2, 8) \
    X(o_proj, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(residual, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(mlp_in, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(mlp_normed, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(mlp_normed_h, 8 * IFN_INKLING_HIDDEN * 2, 8) \
    X(ctrl_msg, 3 * 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(ctrl_cat, 3 * 8 * 2 * IFN_INKLING_HIDDEN * 4, 8) \
    X(ctrl_d, 3 * 8 * 64 * 4, 8) \
    X(router_logits, 8 * 128 * 4, 8) \
    X(route_ids, 8 * 8 * 4, 8) \
    X(route_w, 8 * 8 * 4, 8) \
    X(moe_act_h, 8 * 8 * IFN_INKLING_INTERMEDIATE * 2, 8) \
    X(moe_down, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(lm_blk_val, 8 * 1024 * 4, 8) \
    X(lm_blk_idx, 8 * 1024 * 4, 8) \
    X(lm_logits, 8 * IFN_INKLING_VOCAB * 4, 8) \
    X(d_sample_cfg, sizeof(ifn_cuda_c_sample_config), 1) \
    X(d_loopcd_cfg, sizeof(ifn_cuda_c_loop_cd_config), 1) \
    X(loopcd_h1, 8 * IFN_INKLING_HIDDEN * 4, 8) \
    X(loopcd_h2, 8 * IFN_INKLING_HIDDEN * 4, 8)
// clang-format on

typedef struct {
    size_t bytes, begin, exp_groups;
#define IFN_BATCH2_ACT_OFFSET(name, bytes, rows) size_t name;
    IFN_BATCH2_ACTIVATIONS(IFN_BATCH2_ACT_OFFSET)
#undef IFN_BATCH2_ACT_OFFSET
    size_t attn_in[3], attn_in_h[3];
} ifn_batch2_activation;

static inline bool ifn_batch2_activation_init(const ifn_session *s, ifn_batch2_activation *a,
                                              size_t groups) {
    if (!s || !a || !groups || !s->arena)
        return false;
    uintptr_t base = (uintptr_t)s->arena;
    if (!ifn_batch2_span(base, s->capacity, s->p_tokens, 1, &a->bytes) ||
        !ifn_batch2_span(base, a->bytes, s->split_buf, 1, &a->begin))
        return false;
#define IFN_BATCH2_ACT_CHECK(name, extent, rows)                                                   \
    if (!ifn_batch2_span(base, a->bytes, s->name, (extent), &a->name) || a->name < a->begin)       \
        return false;
    IFN_BATCH2_ACTIVATIONS(IFN_BATCH2_ACT_CHECK)
#undef IFN_BATCH2_ACT_CHECK
    if (!ifn_batch2_span(base, a->bytes, s->exp_groups, groups, &a->exp_groups) ||
        a->exp_groups < a->begin)
        return false;
    for (unsigned i = 0; i < 3; i++)
        if (!ifn_batch2_span(base, a->bytes, s->attn_in[i], 8 * IFN_INKLING_HIDDEN * 4,
                             &a->attn_in[i]) ||
            a->attn_in[i] < a->begin ||
            !ifn_batch2_span(base, a->bytes, s->attn_in_h[i], 8 * IFN_INKLING_HIDDEN * 2,
                             &a->attn_in_h[i]) ||
            a->attn_in_h[i] < a->begin)
            return false;
    return true;
}

static inline void ifn_batch2_activation_bind(ifn_session *s, const ifn_batch2_activation *a,
                                              void *base) {
#define IFN_BATCH2_ACT_BIND(name, extent, rows) s->name = (void *)((unsigned char *)base + a->name);
    IFN_BATCH2_ACTIVATIONS(IFN_BATCH2_ACT_BIND)
#undef IFN_BATCH2_ACT_BIND
    s->exp_groups = (unsigned char *)base + a->exp_groups;
    for (unsigned i = 0; i < 3; i++) {
        s->attn_in[i] = (void *)((unsigned char *)base + a->attn_in[i]);
        s->attn_in_h[i] = (void *)((unsigned char *)base + a->attn_in_h[i]);
    }
}

/* Row-contiguous placement is exclusive per lane, not shared writable state.
 * Only qualification uses this fixed B=2 layout; legacy arena geometry is intact. */
typedef struct {
    ifn_batch2_activation lane[IFN_BATCH_LANES];
    size_t bytes, guards[64], guard_count, groups_bytes;
    unsigned temporal;
} ifn_batch2_cohort;

static inline bool ifn_batch2_cohort_take(ifn_batch2_cohort *c, size_t stride,
                                          size_t offsets[IFN_BATCH_LANES]) {
    size_t begin, extent, end;
    if (!stride || !ifn_size_align(c->bytes, 256, &begin) ||
        !ifn_size_mul(stride, IFN_BATCH_LANES, &extent) || !ifn_size_add(begin, extent, &end))
        return false;
    if (c->guard_count >= 64 || !ifn_size_add(end, 256, &c->bytes))
        return false;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        offsets[i] = begin + i * stride;
    c->guards[c->guard_count++] = end;
    return true;
}

static inline bool ifn_batch2_cohort_stride(size_t extent, unsigned rows, size_t *stride) {
    if (!rows || extent % rows)
        return false;
    *stride = extent / rows;
    return rows != 1 || ifn_size_align(*stride, 256, stride);
}

static inline bool ifn_batch2_cohort_plan_rows(ifn_batch2_cohort *c, size_t groups,
                                               unsigned temporal) {
    if (!c || !groups || (temporal != 1 && temporal != 2 && temporal != 4) ||
        temporal > 8 / IFN_BATCH_LANES)
        return false;
    *c = (ifn_batch2_cohort){0};
    c->groups_bytes = groups;
    c->temporal = temporal;
    size_t offsets[IFN_BATCH_LANES], stride;
#define IFN_BATCH2_COHORT_FIELD(name, extent, rows)                                                \
    if (!ifn_batch2_cohort_stride((extent), (rows), &stride) ||                                    \
        ((rows) > 1 && !ifn_size_mul(stride, temporal, &stride)))                                  \
        return false;                                                                              \
    if (!ifn_batch2_cohort_take(c, stride, offsets))                                               \
        return false;                                                                              \
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)                                                 \
        c->lane[i].name = offsets[i];
    IFN_BATCH2_ACTIVATIONS(IFN_BATCH2_COHORT_FIELD)
#undef IFN_BATCH2_COHORT_FIELD
    if (!ifn_size_align(groups, 256, &stride) || !ifn_batch2_cohort_take(c, stride, offsets))
        return false;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        c->lane[i].exp_groups = offsets[i];
    for (unsigned j = 0; j < 3; j++) {
        if (!ifn_batch2_cohort_take(c, temporal * IFN_INKLING_HIDDEN * 4, offsets))
            return false;
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            c->lane[i].attn_in[j] = offsets[i];
        if (!ifn_batch2_cohort_take(c, temporal * IFN_INKLING_HIDDEN * 2, offsets))
            return false;
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            c->lane[i].attn_in_h[j] = offsets[i];
    }
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        c->lane[i].bytes = c->bytes;
    return true;
}

#ifndef IFN_AMALGAMATION_INTERNAL /* modular qualification fixtures only */
static inline bool ifn_batch2_cohort_plan(ifn_batch2_cohort *c, size_t groups) {
    return ifn_batch2_cohort_plan_rows(c, groups, 1);
}
#endif

static inline int ifn_batch2_cohort_clear(ifn_session *s, const ifn_batch2_cohort *c, void *base,
                                          unsigned lane) {
    if (lane >= IFN_BATCH_LANES)
        return 1;
#define IFN_BATCH2_COHORT_CLEAR(name, extent, rows)                                                \
    if (ifn_cuda_memset_async((unsigned char *)base + c->lane[lane].name, 0,                       \
                              ((extent) / (rows)) * ((rows) > 1 ? c->temporal : 1), s->stream))    \
        return 1;
    IFN_BATCH2_ACTIVATIONS(IFN_BATCH2_COHORT_CLEAR)
#undef IFN_BATCH2_COHORT_CLEAR
    if (ifn_cuda_memset_async((unsigned char *)base + c->lane[lane].exp_groups, 0, c->groups_bytes,
                              s->stream))
        return 1;
    for (unsigned j = 0; j < 3; j++)
        if (ifn_cuda_memset_async((unsigned char *)base + c->lane[lane].attn_in[j], 0,
                                  c->temporal * IFN_INKLING_HIDDEN * 4, s->stream) ||
            ifn_cuda_memset_async((unsigned char *)base + c->lane[lane].attn_in_h[j], 0,
                                  c->temporal * IFN_INKLING_HIDDEN * 2, s->stream))
            return 1;
    return 0;
}

#ifndef IFN_AMALGAMATION_INTERNAL /* modular qualification fixtures only */
static inline int ifn_batch2_cohort_guards(ifn_session *s, const ifn_batch2_cohort *c, void *base) {
    unsigned char bytes[256];
    if (s->device.backend.sync(s->device.backend.context, s->stream))
        return 1;
    for (size_t i = 0; i < c->guard_count; i++) {
        if (ifn_cuda_memcpy_d2h(bytes, (unsigned char *)base + c->guards[i], sizeof bytes))
            return 1;
        for (size_t j = 0; j < sizeof bytes; j++)
            if (bytes[j] != 0xa5)
                return 1;
    }
    return 0;
}
#endif

#undef IFN_BATCH2_ACTIVATIONS
#endif /* modular or CUDA-enabled amalgamation */
#endif
