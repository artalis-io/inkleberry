/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 tensorfish; Copyright (c) 2026 Artalis
 * Shared target-forward phases. Statements preserve the released launch order;
 * independent lanes own both history and every activation crossing a phase. */
#ifndef IFN_ENGINE_FORWARD_PHASES_H
#define IFN_ENGINE_FORWARD_PHASES_H
#include "engine_internal.h"

/* Modular GPU clients include these directly; CPU-only amalgamations omit them. */
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)

#ifdef IFN_TEST_NUMERICS
void ifn_test_numeric_trace(ifn_session *, int32_t, unsigned, const char *, const float *, size_t);
#define IFN_NUMERIC_TAP(visit, stage, data, width)                                                 \
    ifn_test_numeric_trace(s, batch, visit, stage, data, width)
#else
#define IFN_NUMERIC_TAP(visit, stage, data, width) ((void)0)
#endif

typedef struct {
    int32_t blocks;
    bool prior, pending;
} ifn_forward_state;

static inline void ifn_forward_begin(ifn_session *s, int32_t batch, ifn_forward_state *state) {
    *state = (ifn_forward_state){0};
    ifn_launch_embed_norm(s->model.embed, s->model.embed_norm, s->d_tokens, s->hidden, batch,
                          s->stream);
    if (s->vision)
        ifn_vision_session_apply(s, s->position, batch, s->hidden);
    IFN_NUMERIC_TAP(0, "embedding", s->hidden, 2304);
}

static inline void ifn_forward_input_norm(ifn_session *s, int32_t batch, unsigned vi,
                                          ifn_forward_state *state) {
    (void)state;
    const ifn_ar_model *w = &s->model;
    void *stream = s->stream;
    ifn_visit v = s->schedule[vi];
    unsigned l = s->schedule[vi].layer;
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    float *pre_tap = NULL;
    if (v.loop && l == IFN_INKLING_LOOP_START) {
        if (v.pass == 0)
            pre_tap = s->prelude;
        else {
            ifn_launch_extract_block(s->blocks, 4, 2, s->saved, batch, stream);
            ifn_launch_rmsnorm(s->hidden, NULL, s->prior_last, batch, 2304, 2304, 1e-6f, stream);
            ifn_ar_check(
                s,
                ifn_cuda_memcpy_d2d_async(s->hidden, s->prelude, (size_t)batch * 2304 * 4, stream),
                "restore prelude");
            state->blocks = 1;
            state->prior = true;
        }
    }
    if (s->use_mtp && (vi == 5 || vi == 23 || vi == 41)) {
        unsigned slot = vi == 5 ? 0 : vi == 23 ? 1 : 2;
        pre_tap = s->taps + (size_t)slot * (size_t)batch * 2304;
    }
    bool use_prior = v.loop && state->prior, distinct = v.global || use_prior;
    float *partial = IFN_MINI_BLOCK_START(l) ? s->partial : NULL;
    bool half = lw->w_qrgs.kind != 0;
    const void *n[3] = {NULL, NULL, NULL};
    float *o[3] = {NULL, NULL, NULL};
    void *oh[3] = {NULL, NULL, NULL};
    int32_t count = 1;
    if (!distinct) {
        n[0] = lw->attn_norm;
        o[0] = s->attn_in[0];
        oh[0] = half ? s->attn_in_h[0] : NULL;
    } else if (v.global && !use_prior) {
        n[0] = lw->q_in_norm;
        n[1] = lw->k_in_norm;
        n[2] = lw->v_in_norm;
        for (unsigned j = 0; j < 3; j++) {
            o[j] = s->attn_in[j];
            oh[j] = half ? s->attn_in_h[j] : NULL;
        }
        count = 3;
    } else if (v.global) {
        for (unsigned j = 0; j < 3; j++)
            o[j] = s->attn_in[j];
        count = 3;
    } else
        o[0] = s->mlp_in;
    if (state->pending) {
        const ifn_layer *prev = &w->layers[s->schedule[vi - 1].layer];
        ifn_launch_mega_mlp_post_next_depth_norm(
            s->moe_down, 0, prev->mlp_sconv_w, s->mlp_ring[vi - 1], s->residual, s->hidden, pre_tap,
            NULL, partial, s->blocks, state->blocks, w->attn_queries[l - 1], n[0], n[1], n[2], o[0],
            o[1], o[2], oh[0], oh[1], oh[2], count, batch, s->d_pos, NULL, NULL, NULL,
            vi == IFN_MINI_TAIL_VISIT ? s->loopcd_h1 : NULL,
            vi == IFN_MINI_TAIL_VISIT ? s->loopcd_h2 : NULL,
            vi == IFN_MINI_TAIL_VISIT ? s->d_loopcd_cfg : NULL, stream);
    } else
        ifn_launch_fused_depth_norm(s->hidden, partial, s->blocks, state->blocks,
                                    l ? w->attn_queries[l - 1] : NULL, n[0], n[1], n[2], o[0], o[1],
                                    o[2], oh[0], oh[1], oh[2], count, batch, stream);
}

static inline void ifn_forward_input_controller(ifn_session *s, int32_t batch, unsigned vi,
                                                const ifn_forward_state *state) {
    const ifn_ar_model *w = &s->model;
    void *stream = s->stream;
    ifn_visit v = s->schedule[vi];
    unsigned l = v.layer;
    const ifn_layer *lw = &w->layers[l];
    bool use_prior = v.loop && state->prior, half = lw->w_qrgs.kind != 0;
    if (use_prior) {
        unsigned loc = l - IFN_INKLING_LOOP_START;
        float *xs[3] = {v.global ? s->attn_in[0] : s->mlp_in, v.global ? s->attn_in[1] : s->mlp_in,
                        v.global ? s->attn_in[2] : s->mlp_in};
        float *outs[3] = {s->attn_in[0], s->attn_in[1], s->attn_in[2]};
        void *out_h[3] = {s->attn_in_h[0], s->attn_in_h[1], s->attn_in_h[2]};
        const float *queries[3] = {w->cross_pass_queries + 2 * loc * 2304,
                                   w->cross_pass_kv_queries + 2 * loc * 2304,
                                   w->cross_pass_kv_queries + (2 * loc + 1) * 2304};
        const ifn_cuda_c_controller_weights *cw[3] = {&lw->ctrl[0], &lw->ctrl[1], &lw->ctrl[2]};
        const void *norms[3] = {v.global ? lw->q_in_norm : lw->attn_norm,
                                v.global ? lw->k_in_norm : lw->attn_norm,
                                v.global ? lw->v_in_norm : lw->attn_norm};
        if (s->weights->config.mode == 2)
            ifn_launch_controller_mega_nvfp4(xs, s->saved, s->prior_last, queries, cw, norms, outs,
                                             half ? out_h : NULL, 3, batch, stream);
        else
            ifn_launch_controller_merge_batched(xs, s->saved, s->prior_last, queries, cw, norms,
                                                outs, half ? out_h : NULL, 3, s->ctrl_msg,
                                                s->ctrl_cat, s->ctrl_d, batch, stream);
    }
    IFN_NUMERIC_TAP(vi, "attention_input", s->attn_in[0], 2304);
}

static inline void ifn_forward_input(ifn_session *s, int32_t batch, unsigned vi,
                                     ifn_forward_state *state) {
    ifn_forward_input_norm(s, batch, vi, state);
    ifn_forward_input_controller(s, batch, vi, state);
}

static inline void ifn_forward_qkv(ifn_session *s, int32_t batch, unsigned vi,
                                   ifn_forward_state *state) {
    (void)state;
    void *stream = s->stream;
    ifn_visit v = s->schedule[vi];
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    bool distinct = v.global || (v.loop && state->prior);
    bool half = lw->w_qrgs.kind != 0;
    float *in_q = s->attn_in[0], *in_k = s->attn_in[distinct ? 1 : 0],
          *in_v = s->attn_in[distinct ? 2 : 0];
    if (half)
        ifn_launch_qkvrg_fused(&lw->w_qrgs, &lw->w_k, &lw->w_v, s->attn_in_h[0],
                               s->attn_in_h[distinct ? 1 : 0], s->attn_in_h[distinct ? 2 : 0],
                               s->qrgs, s->k_proj, s->v_proj, batch, stream);
    else {
        ifn_launch_linear(&lw->w_qrgs, in_q, s->qrgs, batch, 0, stream);
        ifn_launch_linear(&lw->w_k, in_k, s->k_proj, batch, 0, stream);
        ifn_launch_linear(&lw->w_v, in_v, s->v_proj, batch, 0, stream);
    }
    IFN_NUMERIC_TAP(vi, "qrgs", s->qrgs, 6552);
    IFN_NUMERIC_TAP(vi, "key_projection", s->k_proj, 1024);
}

static inline void ifn_forward_attention(ifn_session *s, int32_t batch, unsigned vi,
                                         ifn_forward_state *state) {
    (void)state;
    void *stream = s->stream;
    ifn_visit v = s->schedule[vi];
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    bool distinct = v.global || (v.loop && state->prior);
    bool half = lw->w_qrgs.kind != 0;
    float *in_k = s->attn_in[distinct ? 1 : 0], *in_v = s->attn_in[distinct ? 2 : 0];
    if (v.global)
        ifn_launch_mega_global_sconv_prep_store(
            s->qrgs, s->k_proj, s->v_proj, in_k, in_v, lw->k_sconv_w, lw->v_sconv_w,
            lw->k_sconv_proj, lw->v_sconv_proj, s->k_ring[vi], s->v_ring[vi], lw->q_clip_scale,
            lw->rel_clip_scale, s->k_cache[vi], s->v_cache[vi], s->k_scale[vi], s->v_scale[vi],
            (uint8_t)s->config.kv_format, s->kv_cap[vi], batch, s->d_pos, stream);
    else
        ifn_launch_mega_local_sconv_prep_store(
            s->qrgs, s->k_proj, s->v_proj, lw->k_sconv_w, lw->v_sconv_w, s->k_ring[vi],
            s->v_ring[vi], lw->q_clip_scale, lw->rel_clip_scale, s->k_cache[vi], s->v_cache[vi],
            s->kv_cap[vi], batch, s->d_pos, stream);
    ifn_launch_relative_attention_gated(
        s->qrgs, lw->rel_logits_proj, s->k_cache[vi], s->v_cache[vi], s->k_scale[vi],
        s->v_scale[vi], v.global ? (uint8_t)s->config.kv_format : 0, s->split_buf,
        half ? NULL : s->attn_gated, half ? s->attn_gated_h : NULL, s->kv_cap[vi],
        v.global ? 0 : 1024, batch, s->d_pos, stream);
}

static inline void ifn_forward_output(ifn_session *s, int32_t batch, unsigned vi,
                                      ifn_forward_state *state) {
    (void)state;
    void *stream = s->stream;
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    bool half = lw->w_qrgs.kind != 0;
    if (half)
        ifn_launch_linear_h(&lw->w_o, s->attn_gated_h, s->o_proj, batch, 0, stream);
    else
        ifn_launch_linear(&lw->w_o, s->attn_gated, s->o_proj, batch, 0, stream);
    IFN_NUMERIC_TAP(vi, "attention_output_projection", s->o_proj, 2304);
}

static inline void ifn_forward_mlp_norm(ifn_session *s, int32_t batch, unsigned vi,
                                        ifn_forward_state *state) {
    (void)state;
    const ifn_ar_model *w = &s->model;
    void *stream = s->stream;
    ifn_visit v = s->schedule[vi];
    unsigned l = s->schedule[vi].layer;
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    bool use_prior = v.loop && state->prior;
    bool boundary = IFN_MINI_BLOCK_START(l);
    ifn_launch_mega_attn_post_mlp_in(
        s->o_proj, lw->attn_sconv_w, s->attn_ring[vi], s->hidden, s->partial, s->blocks,
        state->blocks, boundary ? 1 : 0, s->residual, w->mlp_queries[l],
        use_prior ? NULL : lw->mlp_norm, use_prior ? s->mlp_in : s->mlp_normed,
        use_prior ? NULL : s->mlp_normed_h, batch, s->d_pos, NULL, NULL, NULL, stream);
    if (boundary)
        state->blocks++;
}

static inline void ifn_forward_mlp_controller(ifn_session *s, int32_t batch, unsigned vi,
                                              const ifn_forward_state *state) {
    const ifn_ar_model *w = &s->model;
    void *stream = s->stream;
    unsigned l = s->schedule[vi].layer;
    const ifn_layer *lw = &w->layers[l];
    bool use_prior = s->schedule[vi].loop && state->prior;
    if (use_prior) {
        float *xs[1] = {s->mlp_in}, *outs[1] = {s->mlp_normed};
        void *outs_h[1] = {s->mlp_normed_h};
        const float *q[3] = {w->cross_pass_queries + (2 * (l - IFN_INKLING_LOOP_START) + 1) * 2304,
                             NULL, NULL};
        const ifn_cuda_c_controller_weights *cw[3] = {&lw->ctrl[3], NULL, NULL};
        const void *norms[3] = {lw->mlp_norm, NULL, NULL};
        if (s->weights->config.mode == 2)
            ifn_launch_controller_mega_nvfp4(xs, s->saved, s->prior_last, q, cw, norms, outs,
                                             outs_h, 1, batch, stream);
        else
            ifn_launch_controller_merge_batched(xs, s->saved, s->prior_last, q, cw, norms, outs,
                                                outs_h, 1, s->ctrl_msg, s->ctrl_cat, s->ctrl_d,
                                                batch, stream);
    }
}

static inline void ifn_forward_mlp_input(ifn_session *s, int32_t batch, unsigned vi,
                                         ifn_forward_state *state) {
    ifn_forward_mlp_norm(s, batch, vi, state);
    ifn_forward_mlp_controller(s, batch, vi, state);
}

static inline void ifn_forward_experts(ifn_session *s, int32_t batch, unsigned vi,
                                       ifn_forward_state *state) {
    (void)state;
    void *stream = s->stream;
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    if (s->weights->config.mode == 2)
        ifn_launch_route_topk_nvfp4(s->mlp_normed_h, &lw->router_nvfp4, lw->router_bias,
                                    s->router_logits, s->route_ids, s->route_w, NULL, batch,
                                    stream);
    else
        ifn_launch_route_topk(s->mlp_normed, lw->router_w, lw->router_bias, s->router_logits,
                              s->route_ids, s->route_w, NULL, batch, stream);
    IFN_NUMERIC_TAP(vi, "router_logits", s->router_logits, 128);
    IFN_NUMERIC_TAP(vi, "router_weights", s->route_w, 8);
    ifn_launch_moe_gate_up_h(&lw->w13, s->mlp_normed_h, s->route_ids, s->exp_groups, s->moe_act_h,
                             batch, stream);
    ifn_launch_moe_down_h(&lw->w2, s->moe_act_h, s->route_ids, s->route_w, s->exp_groups,
                          s->moe_down, batch, stream);
    IFN_NUMERIC_TAP(vi, "moe_output", s->moe_down, 2304);
}

static inline void ifn_forward_post(ifn_session *s, int32_t batch, unsigned vi,
                                    ifn_forward_state *state) {
    (void)state;
    void *stream = s->stream;
    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
    if (vi == 17 || vi == 29) {
        ifn_launch_mega_mlp_post_res(s->moe_down, 0, lw->mlp_sconv_w, s->mlp_ring[vi], s->residual,
                                     s->hidden, vi == 17 ? s->loopcd_h1 : s->loopcd_h2, batch,
                                     s->d_pos, NULL, NULL, NULL, stream);
        state->pending = false;
    } else
        state->pending = true;
}

static inline void ifn_forward_finish(ifn_session *s, int32_t batch, bool lm,
                                      const ifn_forward_state *state) {
    const ifn_ar_model *w = &s->model;
    void *stream = s->stream;
    ifn_launch_mega_mlp_post_next_depth_norm(
        s->moe_down, 0, w->layers[s->schedule[47].layer].mlp_sconv_w, s->mlp_ring[47], s->residual,
        s->hidden, NULL, s->use_mtp ? s->taps + 3 * (size_t)batch * 2304 : NULL, NULL, s->blocks,
        state->blocks, w->output_query, w->final_norm, NULL, NULL, s->mlp_normed, NULL, NULL, NULL,
        NULL, NULL, 1, batch, s->d_pos, NULL, NULL, NULL, NULL, NULL, NULL, stream);
    ifn_spec_commit(s, s->taps, batch, s->d_pos);
    IFN_NUMERIC_TAP(48, "final_norm", s->mlp_normed, 2304);
    if (lm)
        ifn_launch_lm_head_argmax(
            &w->unembed, s->mlp_normed, s->d_next_tokens, s->lm_logits, s->lm_blk_val,
            s->lm_blk_idx, s->d_sample_cfg, s->d_pos, s->verifying ? s->d_drafts : NULL,
            s->verifying ? s->d_draft_probs : NULL, s->verifying ? s->d_draft_q_sel : NULL,
            s->verifying ? s->d_draft_is_delta : NULL,
            s->verifying ? w->dspark.inv_draft_vocab_ids : NULL, w->dspark.draft_vocab_size, batch,
            stream);
    if (lm) {
        IFN_NUMERIC_TAP(48, "logits", s->lm_logits, 200058);
    }
}

#undef IFN_NUMERIC_TAP
#endif /* modular GPU or CUDA-enabled amalgamation */
#endif
