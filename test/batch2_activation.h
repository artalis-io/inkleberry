/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TEST_BATCH2_ACTIVATION_H
#define IFN_TEST_BATCH2_ACTIVATION_H
#include "batch2_state.h"

/* Conservative first prototype: private existing decode workspace, including
 * all scratch, rather than guessing which values survive a phase boundary.
 * Prefill workspace, weights, stream, graphs and host atomics remain shared. */
// clang-format off
#define IFN_BATCH2_ACTIVATIONS(X) \
    X(split_buf, 2050000 * 4) \
    X(d_pos, 4) \
    X(d_tokens, 8 * 4) \
    X(d_next_tokens, 8 * 4) \
    X(hidden, 8 * IFN_INKLING_HIDDEN * 4) \
    X( prelude, 8 * IFN_INKLING_HIDDEN * 4) \
    X(partial, 8 * IFN_INKLING_HIDDEN * 4) \
    X(blocks, 8 * 4 * IFN_INKLING_HIDDEN * 4) \
    X(saved, 8 * IFN_INKLING_HIDDEN * 4) \
    X( prior_last, 8 * IFN_INKLING_HIDDEN * 4) \
    X(qrgs, 8 * 6552 * 4) \
    X(k_proj, 8 * IFN_INKLING_KV * 4) \
    X(v_proj, 8 * IFN_INKLING_KV * 4) \
    X( attn_gated, 8 * IFN_INKLING_QUERY * 4) \
    X(attn_gated_h, 8 * IFN_INKLING_QUERY * 2) \
    X(o_proj, 8 * IFN_INKLING_HIDDEN * 4) \
    X(residual, 8 * IFN_INKLING_HIDDEN * 4) \
    X( mlp_in, 8 * IFN_INKLING_HIDDEN * 4) \
    X(mlp_normed, 8 * IFN_INKLING_HIDDEN * 4) \
    X(mlp_normed_h, 8 * IFN_INKLING_HIDDEN * 2) \
    X(ctrl_msg, 3 * 8 * IFN_INKLING_HIDDEN * 4) \
    X(ctrl_cat, 3 * 8 * 2 * IFN_INKLING_HIDDEN * 4) \
    X(ctrl_d, 3 * 8 * 64 * 4) \
    X(router_logits, 8 * 128 * 4) \
    X(route_ids, 8 * 8 * 4) \
    X(route_w, 8 * 8 * 4) \
    X(moe_act_h, 8 * 8 * IFN_INKLING_INTERMEDIATE * 2) \
    X(moe_down, 8 * IFN_INKLING_HIDDEN * 4) \
    X(lm_blk_val, 8 * 1024 * 4) \
    X(lm_blk_idx, 8 * 1024 * 4) \
    X(lm_logits, 8 * IFN_INKLING_VOCAB * 4) \
    X(d_sample_cfg, sizeof(ifn_cuda_c_sample_config)) \
    X(d_loopcd_cfg, sizeof(ifn_cuda_c_loop_cd_config)) \
    X(loopcd_h1, 8 * IFN_INKLING_HIDDEN * 4) \
    X(loopcd_h2, 8 * IFN_INKLING_HIDDEN * 4)
// clang-format on

typedef struct {
    size_t bytes, begin, exp_groups;
#define IFN_BATCH2_ACT_OFFSET(name, bytes) size_t name;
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
#define IFN_BATCH2_ACT_CHECK(name, extent)                                                         \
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
#define IFN_BATCH2_ACT_BIND(name, extent) s->name = (void *)((unsigned char *)base + a->name);
    IFN_BATCH2_ACTIVATIONS(IFN_BATCH2_ACT_BIND)
#undef IFN_BATCH2_ACT_BIND
    s->exp_groups = (unsigned char *)base + a->exp_groups;
    for (unsigned i = 0; i < 3; i++) {
        s->attn_in[i] = (void *)((unsigned char *)base + a->attn_in[i]);
        s->attn_in_h[i] = (void *)((unsigned char *)base + a->attn_in_h[i]);
    }
}

#undef IFN_BATCH2_ACTIVATIONS
#endif
