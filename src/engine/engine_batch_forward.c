/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Fixed B2 grouped MMA AR launch policy extracted from the qualified prototype.
 * Shared phase functions and CUDA mathematics are unchanged. */
#include "engine_batch_internal.h"
#include "engine_forward_phases.h"
#include "batch_row_attention.h"

static void ifn_batch_lane_bind(ifn_batch_executor *e, unsigned lane) {
    ifn_batch2_bind(e->session, &e->inventory, e->lane[lane].history);
    if (e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1)
        ifn_batch_mtp_bind(e->session, &e->mtp, e->lane[lane].history);
    ifn_batch2_activation_bind(e->session, &e->cohort.lane[lane], e->arena);
}

static void ifn_batch_group_bind(ifn_batch_executor *e) {
    ifn_batch2_activation_bind(e->session, &e->cohort.lane[0], e->arena);
}

int ifn_batch_forward(ifn_batch_executor *e) {
    ifn_session *s = e->session;
    const int32_t temporal = (int32_t)e->cohort.temporal;
    const int32_t rows = IFN_BATCH_WIDTH * temporal;
    if (temporal == 2) {
        s->use_mtp = true;
        for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++)
            for (unsigned row = 0; row < 2; row++)
                e->attention_positions[i][row] = e->lane[i].position + (int32_t)row;
        if (ifn_cuda_memcpy_h2d_async(e->device_positions, e->attention_positions,
                                      sizeof e->attention_positions, s->stream))
            return 1;
    }
    ifn_forward_state states[IFN_BATCH_WIDTH];
    unsigned anchor = 0, active = 0;
    for (int32_t i = 0; i < rows; i++)
        e->next[i] = -1;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        if (!e->lane[i].active)
            continue;
        active++;
        anchor = i;
        ifn_batch_lane_bind(e, i);
        if (ifn_cuda_memcpy_h2d_async(s->d_tokens,
                                      temporal == 1 ? &e->lane[i].token : e->lane[i].verify_tokens,
                                      (size_t)temporal * 4, s->stream) ||
            ifn_cuda_memcpy_h2d_async(s->d_pos, &e->lane[i].position, 4, s->stream))
            return 1;
        ifn_forward_begin(s, temporal, &states[i]);
    }
    if (!active)
        return 1;
    for (unsigned vi = 0; vi < IFN_INKLING_VISITS; vi++) {
#define IFN_BATCH_PHASE(name)                                                                      \
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {                                               \
        if (!e->lane[i].active)                                                                    \
            continue;                                                                              \
        ifn_batch_lane_bind(e, i);                                                                 \
        ifn_forward_##name(s, temporal, vi, &states[i]);                                           \
    }
        IFN_BATCH_PHASE(input_norm)
        ifn_batch_group_bind(e);
        ifn_forward_input_controller(s, rows, vi, &states[anchor]);
        ifn_forward_qkv(s, rows, vi, &states[anchor]);
        if (temporal == 1) {
            IFN_BATCH_PHASE(attention)
        } else {
            for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
                if (!e->lane[i].active)
                    continue;
                ifn_batch_lane_bind(e, i);
                ifn_forward_row_attention(s, temporal, vi, &states[i],
                                          (const int32_t *)e->device_positions + 2 * i);
            }
        }
        ifn_batch_group_bind(e);
        ifn_forward_output(s, rows, vi, &states[anchor]);
        IFN_BATCH_PHASE(mlp_norm)
        ifn_batch_group_bind(e);
        ifn_forward_mlp_controller(s, rows, vi, &states[anchor]);
        /* Preserve the qualified expert policy, including its lone-lane path. */
        if (active == 1)
            ifn_batch_lane_bind(e, anchor);
        ifn_forward_experts(s, active == 1 ? temporal : rows, vi, NULL);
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
        ifn_forward_finish(s, temporal, false, &states[i]);
        if (ifn_cuda_memcpy_d2d_async(e->norm + i * (size_t)temporal * IFN_INKLING_HIDDEN,
                                      s->mlp_normed, (size_t)temporal * IFN_INKLING_HIDDEN * 4,
                                      s->stream))
            return 1;
    }
    ifn_batch_group_bind(e);
    if (ifn_cuda_memcpy_h2d_async(s->d_sample_cfg, &e->sample, sizeof e->sample, s->stream))
        return 1;
    ifn_launch_lm_head_argmax(&s->model.unembed, e->norm, s->d_next_tokens, s->lm_logits,
                              s->lm_blk_val, s->lm_blk_idx, s->d_sample_cfg, s->d_pos, NULL, NULL,
                              NULL, NULL, NULL, 0, rows, s->stream);
    return s->status != IFN_OK || ifn_cuda_launch_status() ||
           ifn_cuda_memcpy_d2h_async(e->next, s->d_next_tokens, (size_t)rows * sizeof *e->next,
                                     s->stream);
}

/* Same one-proposal DSpark call as the qualified private client. Draft history
 * is lane-owned. No output callback or scheduling decision occurs here. */
int ifn_batch_spec_propose(ifn_batch_executor *e) {
    ifn_session *s = e->session;
    s->use_mtp = true;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        ifn_batch_lane *lane = &e->lane[i];
        if (!lane->active)
            continue;
        lane->verify_tokens[0] = lane->token;
        ifn_batch_lane_bind(e, i);
        if (ifn_cuda_memcpy_h2d_async(s->d_sample_cfg, &e->sample, sizeof e->sample, s->stream) ||
            ifn_cuda_memcpy_h2d_async(s->d_anchor, &lane->token, 4, s->stream) ||
            ifn_cuda_memcpy_h2d_async(s->d_pos, &lane->position, 4, s->stream))
            return 1;
        ifn_spec_draft(s, 1, NULL);
        if (s->status != IFN_OK || ifn_cuda_launch_status() ||
            ifn_cuda_memcpy_d2h_async(&lane->verify_tokens[1], s->d_drafts, 4, s->stream) ||
            s->device.backend.sync(s->device.backend.context, s->stream))
            return 1;
        if (lane->verify_tokens[1] < 0 || lane->verify_tokens[1] >= IFN_INKLING_VOCAB)
            return 1;
    }
    return 0;
}

/* The existing device verifier owns acceptance. Readbacks stay in the retained
 * executor until the caller's synchronized handoff, even on a failed operation. */
int ifn_batch_spec_verify(ifn_batch_executor *e) {
    ifn_session *s = e->session;
    ifn_batch_group_bind(e);
    int32_t *predictions = s->d_next_tokens;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        if (!e->lane[i].active)
            continue;
        ifn_batch_lane_bind(e, i);
        ifn_launch_spec_verify(predictions + 2 * i, s->d_drafts, 2, s->d_accepted, s->d_num_acc,
                               s->d_pos, s->d_anchor, s->stream);
        ifn_batch_spec_result *r = &e->spec_result[i];
        if (ifn_cuda_memcpy_d2h_async(r->accepted, s->d_accepted, sizeof r->accepted, s->stream) ||
            ifn_cuda_memcpy_d2h_async(&r->count, s->d_num_acc, 4, s->stream) ||
            ifn_cuda_memcpy_d2h_async(&r->position, s->d_pos, 4, s->stream) ||
            ifn_cuda_memcpy_d2h_async(&r->anchor, s->d_anchor, 4, s->stream))
            return 1;
    }
    return ifn_cuda_launch_status();
}
