/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 tensorfish; Copyright (c) 2026 Artalis
 * Two-pass target and optional DSpark workspace layout. B<=8 matches
 * target-forward geometry; prefix checkpoints are separately owned host memory. */
#include "engine_internal.h"
#include "mini_state.h"

static void *ifn_engine_layout_local_address(ifn_session *s, ifn_state_region region) {
    return s->arena && region.bytes ? (unsigned char *)s->arena + region.offset : NULL;
}

static void *ifn_engine_layout_local_take(ifn_session *s, ifn_state_layout *layout, size_t count,
                                          size_t width) {
    ifn_state_region region;
    if (s->status != IFN_OK)
        return NULL;
    if (!ifn_state_append(layout, count, width, &region)) {
        s->status = IFN_LIMIT;
        return NULL;
    }
    return ifn_engine_layout_local_address(s, region);
}

static bool ifn_engine_layout_local_history(ifn_session *s, ifn_state_layout *layout) {
    ifn_ar_schedule(s->schedule);
    for (unsigned i = 0; i < IFN_INKLING_VISITS; i++) {
        ifn_mini_history h;
        if (!ifn_mini_plan_visit(layout, s->schedule[i], s->config.context_tokens,
                                 s->config.kv_format, &h))
            return false;
        s->kv_cap[i] = h.capacity;
        s->k_cache[i] = ifn_engine_layout_local_address(s, h.k_cache);
        s->v_cache[i] = ifn_engine_layout_local_address(s, h.v_cache);
        s->k_scale[i] = ifn_engine_layout_local_address(s, h.k_scale);
        s->v_scale[i] = ifn_engine_layout_local_address(s, h.v_scale);
        s->k_ring[i] = ifn_engine_layout_local_address(s, h.k_ring);
        s->v_ring[i] = ifn_engine_layout_local_address(s, h.v_ring);
        s->attn_ring[i] = ifn_engine_layout_local_address(s, h.attn_ring);
        s->mlp_ring[i] = ifn_engine_layout_local_address(s, h.mlp_ring);
    }
    if (s->weights->config.with_mtp) {
        for (unsigned i = 0; i < IFN_INKLING_MTP_LAYERS; i++) {
            ifn_mini_history h;
            if (!ifn_mini_plan_draft(layout, i, s->config.context_tokens, s->config.kv_format, &h))
                return false;
            s->ds_cap[i] = h.capacity;
            s->ds_k[i] = ifn_engine_layout_local_address(s, h.k_cache);
            s->ds_v[i] = ifn_engine_layout_local_address(s, h.v_cache);
            s->ds_ks[i] = ifn_engine_layout_local_address(s, h.k_scale);
            s->ds_vs[i] = ifn_engine_layout_local_address(s, h.v_scale);
        }
        ifn_state_region ring;
        if (!ifn_state_append(layout, 1, IFN_MINI_RESIDUAL_RING_BYTES, &ring))
            return false;
        s->ds_f_ring = ifn_engine_layout_local_address(s, ring);
    }
    return true;
}

void ifn_ar_layout(ifn_session *s, size_t groups) {
    s->offset = s->allocations = 0;
    if (s->status != IFN_OK)
        return;
    ifn_state_layout layout = {IFN_MINI_STATE_ALIGNMENT, s->arena ? s->capacity : SIZE_MAX, 0, 0};
    if (!ifn_engine_layout_local_history(s, &layout)) {
        s->status = IFN_LIMIT;
        return;
    }
    /* Preserve the native workspace order. Speculative lanes also own the
     * draft scratch before split_buf. Ordinary lanes share all workspace. */
#define IFN_ENGINE_LAYOUT_LOCAL_F(name, n)                                                         \
    s->name = ifn_engine_layout_local_take(s, &layout, (n), 4)
#define IFN_ENGINE_LAYOUT_LOCAL_H(name, n)                                                         \
    s->name = ifn_engine_layout_local_take(s, &layout, (n), 2)
    if (s->weights->config.with_mtp) {
        IFN_ENGINE_LAYOUT_LOCAL_F(taps, 4 * 8 * IFN_INKLING_HIDDEN);
        IFN_ENGINE_LAYOUT_LOCAL_F(ds_mix, 3 * 8 * IFN_INKLING_HIDDEN);
        IFN_ENGINE_LAYOUT_LOCAL_F(ds_kv, 8 * 2 * IFN_INKLING_KV);
        IFN_ENGINE_LAYOUT_LOCAL_F(ds_ws, 2000000);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_anchor, 1);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_drafts, 7);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_accepted, 8);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_num_acc, 1);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_draft_is_delta, 1);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_draft_probs, 7 * IFN_INKLING_VOCAB);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_draft_q_sel, 7);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_conf, 7);
        IFN_ENGINE_LAYOUT_LOCAL_F(d_width, 1);
    }
    IFN_ENGINE_LAYOUT_LOCAL_F(split_buf, 2050000);
    IFN_ENGINE_LAYOUT_LOCAL_F(d_pos, 1);
    IFN_ENGINE_LAYOUT_LOCAL_F(d_tokens, 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(d_next_tokens, 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(hidden, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(prelude, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(partial, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(blocks, 8 * 4 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(saved, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(prior_last, 8 * IFN_INKLING_HIDDEN);
    for (unsigned i = 0; i < 3; i++) {
        s->attn_in[i] = ifn_engine_layout_local_take(s, &layout, 8 * IFN_INKLING_HIDDEN, 4);
        s->attn_in_h[i] = ifn_engine_layout_local_take(s, &layout, 8 * IFN_INKLING_HIDDEN, 2);
    }
    IFN_ENGINE_LAYOUT_LOCAL_F(qrgs, 8 * 6552);
    IFN_ENGINE_LAYOUT_LOCAL_F(k_proj, 8 * IFN_INKLING_KV);
    IFN_ENGINE_LAYOUT_LOCAL_F(v_proj, 8 * IFN_INKLING_KV);
    IFN_ENGINE_LAYOUT_LOCAL_F(attn_gated, 8 * IFN_INKLING_QUERY);
    IFN_ENGINE_LAYOUT_LOCAL_H(attn_gated_h, 8 * IFN_INKLING_QUERY);
    IFN_ENGINE_LAYOUT_LOCAL_F(o_proj, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(residual, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(mlp_in, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(mlp_normed, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_H(mlp_normed_h, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(ctrl_msg, 3 * 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(ctrl_cat, 3 * 8 * 2 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(ctrl_d, 3 * 8 * 64);
    IFN_ENGINE_LAYOUT_LOCAL_F(router_logits, 8 * 128);
    IFN_ENGINE_LAYOUT_LOCAL_F(route_ids, 8 * 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(route_w, 8 * 8);
    s->exp_groups = ifn_engine_layout_local_take(s, &layout, groups, 1);
    IFN_ENGINE_LAYOUT_LOCAL_H(moe_act_h, 8 * 8 * IFN_INKLING_INTERMEDIATE);
    IFN_ENGINE_LAYOUT_LOCAL_F(moe_down, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(lm_blk_val, 8 * 1024);
    IFN_ENGINE_LAYOUT_LOCAL_F(lm_blk_idx, 8 * 1024);
    IFN_ENGINE_LAYOUT_LOCAL_F(lm_logits, 8 * IFN_INKLING_VOCAB);
    s->d_sample_cfg = ifn_engine_layout_local_take(s, &layout, 1, sizeof(ifn_cuda_c_sample_config));
    s->d_loopcd_cfg =
        ifn_engine_layout_local_take(s, &layout, 1, sizeof(ifn_cuda_c_loop_cd_config));
    IFN_ENGINE_LAYOUT_LOCAL_F(loopcd_h1, 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(loopcd_h2, 8 * IFN_INKLING_HIDDEN);

    enum { P = 2048 };

    if (s->weights->config.with_mtp) {
        IFN_ENGINE_LAYOUT_LOCAL_F(p_taps, 4 * P * IFN_INKLING_HIDDEN);
    }
    IFN_ENGINE_LAYOUT_LOCAL_F(p_tokens, P);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_pos_vec, P / 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_hidden, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_prelude, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_partial, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_blocks, P * 4 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_saved, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_prior_last, P * IFN_INKLING_HIDDEN);
    for (unsigned i = 0; i < 3; i++) {
        s->p_attn_in[i] = ifn_engine_layout_local_take(s, &layout, P * IFN_INKLING_HIDDEN, 4);
        s->p_attn_in_h[i] = ifn_engine_layout_local_take(s, &layout, P * IFN_INKLING_HIDDEN, 2);
    }
    IFN_ENGINE_LAYOUT_LOCAL_F(p_qrgs, P * 6552);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_k_proj, P * IFN_INKLING_KV);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_v_proj, P * IFN_INKLING_KV);
    IFN_ENGINE_LAYOUT_LOCAL_H(p_attn_gated_h, P * IFN_INKLING_QUERY);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_o_proj, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_residual, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_mlp_in, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_mlp_normed, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_H(p_mlp_normed_h, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_router_logits, P * 128);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_route_ids, P * 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_route_w, P * 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_exp_offsets, 1024);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_sorted_tok, P * 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_sorted_slot, P * 8);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_sorted_w, P * 8);
    IFN_ENGINE_LAYOUT_LOCAL_H(p_moe_act_h, P * 8 * IFN_INKLING_INTERMEDIATE);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_moe_slot_out, P * 8 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_H(p_w_f16, 6552 * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_ctrl_msg, P * IFN_INKLING_HIDDEN);
    IFN_ENGINE_LAYOUT_LOCAL_H(p_ctrl_cat_h, P * 4608);
    IFN_ENGINE_LAYOUT_LOCAL_F(p_ctrl_d, P * 64);
    IFN_ENGINE_LAYOUT_LOCAL_H(p_ctrl_d_h, P * 64);
    s->p_ctrl_f = s->p_qrgs;
    s->p_ctrl_g = s->p_qrgs ? s->p_qrgs + P * IFN_INKLING_HIDDEN : NULL;
    s->offset = layout.bytes;
    s->allocations = layout.regions;
#undef IFN_ENGINE_LAYOUT_LOCAL_F
#undef IFN_ENGINE_LAYOUT_LOCAL_H
}
