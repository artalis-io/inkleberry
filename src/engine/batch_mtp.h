/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Complete private draft-state binding, checked against the canonical planner.
 * No public session cloning or alternate model geometry. */
#ifndef IFN_ENGINE_BATCH_MTP_H
#define IFN_ENGINE_BATCH_MTP_H
#include "batch_history.h"
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
// clang-format off
#define IFN_MTP_ARRAYS(X) X(ds_k) X(ds_v) X(ds_ks) X(ds_vs)
#define IFN_MTP_SCALARS(X)                                                                         \
    X(ds_f_ring)                                                                                   \
    X(taps) X(ds_mix) X(ds_kv) X(ds_ws) X(d_anchor) X(d_drafts) X(d_accepted) X(d_num_acc)         \
        X(d_draft_is_delta) X(d_draft_probs) X(d_draft_q_sel) X(d_conf) X(d_width)

// clang-format on

typedef struct {
#define IFN_MTP_OFFSET_ARRAY(name) size_t name[IFN_INKLING_MTP_LAYERS];
    IFN_MTP_ARRAYS(IFN_MTP_OFFSET_ARRAY)
#undef IFN_MTP_OFFSET_ARRAY
#define IFN_MTP_OFFSET_SCALAR(name) size_t name;
    IFN_MTP_SCALARS(IFN_MTP_OFFSET_SCALAR)
#undef IFN_MTP_OFFSET_SCALAR
} ifn_batch_mtp_inventory;

static inline bool ifn_batch_mtp_inventory_init(const ifn_session *s, ifn_batch2_inventory *target,
                                                ifn_batch_mtp_inventory *draft, size_t groups) {
    if (!s || !target || !draft || !s->weights || s->weights->config.mode != 2 ||
        !s->weights->config.with_mtp || s->config.kv_format != IFN_KV_FP8 || s->config.use_graphs ||
        s->prefix.enabled || s->verifying || !s->arena)
        return false;
    /* Layout-only descriptor: no stream, execution lease or CUDA operations.
     * Use the real planner rather than duplicating draft dimensions/formats. */
    ifn_session plan = {0};
    plan.weights = s->weights;
    plan.config = s->config;
    plan.arena = s->arena;
    plan.capacity = s->capacity;
    ifn_ar_layout(&plan, groups);
    uintptr_t base = (uintptr_t)s->arena;
    if (plan.status != IFN_OK || plan.offset != s->capacity || plan.split_buf != s->split_buf ||
        !ifn_batch2_span(base, s->capacity, s->split_buf, 1, &target->bytes))
        return false;
#define IFN_MTP_CHECK_FIELD(actual, expected, offset)                                              \
    do {                                                                                           \
        if ((actual) != (expected))                                                                \
            return false;                                                                          \
        if (!(actual))                                                                             \
            (offset) = SIZE_MAX;                                                                   \
        else if (!ifn_batch2_span(base, target->bytes, (actual), 1, &(offset)))                    \
            return false;                                                                          \
    } while (0)
    for (unsigned i = 0; i < IFN_INKLING_VISITS; i++) {
        if (!ifn_batch2_visit_matches(s, i, plan.schedule[i], plan.kv_cap[i]))
            return false;
#define IFN_MTP_TARGET(name) IFN_MTP_CHECK_FIELD(s->name[i], plan.name[i], target->name[i])
        IFN_MTP_TARGET(k_cache);
        IFN_MTP_TARGET(v_cache);
        IFN_MTP_TARGET(k_scale);
        IFN_MTP_TARGET(v_scale);
        IFN_MTP_TARGET(k_ring);
        IFN_MTP_TARGET(v_ring);
        IFN_MTP_TARGET(attn_ring);
        IFN_MTP_TARGET(mlp_ring);
#undef IFN_MTP_TARGET
    }
    for (unsigned i = 0; i < IFN_INKLING_MTP_LAYERS; i++) {
        if (s->ds_cap[i] != plan.ds_cap[i])
            return false;
#define IFN_MTP_CHECK_ARRAY(name) IFN_MTP_CHECK_FIELD(s->name[i], plan.name[i], draft->name[i]);
        IFN_MTP_ARRAYS(IFN_MTP_CHECK_ARRAY)
#undef IFN_MTP_CHECK_ARRAY
    }
#define IFN_MTP_CHECK_SCALAR(name) IFN_MTP_CHECK_FIELD(s->name, plan.name, draft->name);
    IFN_MTP_SCALARS(IFN_MTP_CHECK_SCALAR)
#undef IFN_MTP_CHECK_SCALAR
#undef IFN_MTP_CHECK_FIELD
    return true;
}

static inline void ifn_batch_mtp_bind(ifn_session *s, const ifn_batch_mtp_inventory *v,
                                      void *base) {
    for (unsigned i = 0; i < IFN_INKLING_MTP_LAYERS; i++) {
#define IFN_MTP_BIND_ARRAY(name)                                                                   \
    s->name[i] = v->name[i] == SIZE_MAX ? NULL : (void *)((unsigned char *)base + v->name[i]);
        IFN_MTP_ARRAYS(IFN_MTP_BIND_ARRAY)
#undef IFN_MTP_BIND_ARRAY
    }
#define IFN_MTP_BIND_SCALAR(name)                                                                  \
    s->name = v->name == SIZE_MAX ? NULL : (void *)((unsigned char *)base + v->name);
    IFN_MTP_SCALARS(IFN_MTP_BIND_SCALAR)
#undef IFN_MTP_BIND_SCALAR
}

#undef IFN_MTP_ARRAYS
#undef IFN_MTP_SCALARS
#endif /* modular or CUDA-enabled amalgamation */
#endif
