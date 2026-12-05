/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Fixed B2 grouped MMA AR launch policy extracted from the qualified prototype.
 * Shared phase functions and CUDA mathematics are unchanged. */
#include "engine_batch_internal.h"
#include "engine_forward_phases.h"

static void ifn_batch_lane_bind(ifn_batch_executor *e, unsigned lane) {
    ifn_batch2_bind(e->session, &e->inventory, e->lane[lane].history);
    ifn_batch2_activation_bind(e->session, &e->cohort.lane[lane], e->arena);
}

static void ifn_batch_group_bind(ifn_batch_executor *e) {
    ifn_batch2_activation_bind(e->session, &e->cohort.lane[0], e->arena);
}

int ifn_batch_forward(ifn_batch_executor *e) {
    ifn_session *s = e->session;
    ifn_forward_state states[IFN_BATCH_WIDTH];
    unsigned anchor = 0, active = 0;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        e->next[i] = -1;
        if (!e->lane[i].active)
            continue;
        active++;
        anchor = i;
        ifn_batch_lane_bind(e, i);
        if (ifn_cuda_memcpy_h2d_async(s->d_tokens, &e->lane[i].token, 4, s->stream) ||
            ifn_cuda_memcpy_h2d_async(s->d_pos, &e->lane[i].position, 4, s->stream))
            return 1;
        ifn_forward_begin(s, 1, &states[i]);
    }
    if (!active)
        return 1;
    for (unsigned vi = 0; vi < IFN_INKLING_VISITS; vi++) {
#define IFN_BATCH_PHASE(name)                                                                      \
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {                                               \
        if (!e->lane[i].active)                                                                    \
            continue;                                                                              \
        ifn_batch_lane_bind(e, i);                                                                 \
        ifn_forward_##name(s, 1, vi, &states[i]);                                                  \
    }
        IFN_BATCH_PHASE(input_norm)
        ifn_batch_group_bind(e);
        ifn_forward_input_controller(s, IFN_BATCH_WIDTH, vi, &states[anchor]);
        ifn_forward_qkv(s, IFN_BATCH_WIDTH, vi, &states[anchor]);
        IFN_BATCH_PHASE(attention)
        ifn_batch_group_bind(e);
        ifn_forward_output(s, IFN_BATCH_WIDTH, vi, &states[anchor]);
        IFN_BATCH_PHASE(mlp_norm)
        ifn_batch_group_bind(e);
        ifn_forward_mlp_controller(s, IFN_BATCH_WIDTH, vi, &states[anchor]);
        /* Preserve the qualified expert policy, including its lone-lane path. */
        if (active == 1)
            ifn_batch_lane_bind(e, anchor);
        ifn_forward_experts(s, active == 1 ? 1 : IFN_BATCH_WIDTH, vi, NULL);
        if (s->status != IFN_OK || ifn_cuda_launch_status())
            return 1;
        IFN_BATCH_PHASE(post)
#undef IFN_BATCH_PHASE
        if (s->status != IFN_OK)
            return 1;
    }
    if (ifn_cuda_memset_async(e->norm, 0, e->plan.head_bytes, s->stream))
        return 1;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        if (!e->lane[i].active)
            continue;
        ifn_batch_lane_bind(e, i);
        ifn_forward_finish(s, 1, false, &states[i]);
        if (ifn_cuda_memcpy_d2d_async(e->norm + i * IFN_INKLING_HIDDEN, s->mlp_normed,
                                      IFN_INKLING_HIDDEN * 4, s->stream))
            return 1;
    }
    ifn_batch_group_bind(e);
    if (ifn_cuda_memcpy_h2d_async(s->d_sample_cfg, &e->sample, sizeof e->sample, s->stream))
        return 1;
    ifn_launch_lm_head_argmax(&s->model.unembed, e->norm, s->d_next_tokens, s->lm_logits,
                              s->lm_blk_val, s->lm_blk_idx, s->d_sample_cfg, s->d_pos, NULL, NULL,
                              NULL, NULL, NULL, 0, IFN_BATCH_WIDTH, s->stream);
    return s->status != IFN_OK || ifn_cuda_launch_status() ||
           ifn_cuda_memcpy_d2h_async(e->next, s->d_next_tokens, sizeof e->next, s->stream);
}
