/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private launch-policy experiment: shared projections, existing B1 attention.
 * Borrowed row positions are prepared once per forward; no per-visit host copy. */
#ifndef IFN_TEST_BATCH_SPEC_ATTENTION_H
#define IFN_TEST_BATCH_SPEC_ATTENTION_H

static int ifn_batch2_attention_inputs(ifn_session *s, ifn_batch2_trial *t) {
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        for (unsigned row = 0; row < 2; row++)
            t->host_attention_positions[i][row] = t->lane[i].position + (int32_t)row;
    return ifn_cuda_memcpy_h2d_async(t->attention_positions, t->host_attention_positions,
                                     sizeof t->host_attention_positions, s->stream);
}

static void ifn_batch2_row_attention(ifn_session *s, int32_t batch, unsigned vi,
                                     ifn_forward_state *state, const int32_t *positions) {
    if (batch == 1) {
        ifn_forward_attention(s, batch, vi, state);
        return;
    }
    if (batch != 2 || !positions) {
        s->status = IFN_INVALID_ARGUMENT;
        return;
    }
    const ifn_visit v = s->schedule[vi];
    const ifn_layer *lw = &s->model.layers[v.layer];
    bool distinct = v.global || (v.loop && state->prior);
    bool half = lw->w_qrgs.kind != 0;
    /* Preserve the original causal convolution/KV preparation launches. */
    if (v.global)
        ifn_launch_mega_global_sconv_prep_store(
            s->qrgs, s->k_proj, s->v_proj, s->attn_in[distinct ? 1 : 0],
            s->attn_in[distinct ? 2 : 0], lw->k_sconv_w, lw->v_sconv_w, lw->k_sconv_proj,
            lw->v_sconv_proj, s->k_ring[vi], s->v_ring[vi], lw->q_clip_scale, lw->rel_clip_scale,
            s->k_cache[vi], s->v_cache[vi], s->k_scale[vi], s->v_scale[vi],
            (uint8_t)s->config.kv_format, s->kv_cap[vi], batch, s->d_pos, s->stream);
    else
        ifn_launch_mega_local_sconv_prep_store(
            s->qrgs, s->k_proj, s->v_proj, lw->k_sconv_w, lw->v_sconv_w, s->k_ring[vi],
            s->v_ring[vi], lw->q_clip_scale, lw->rel_clip_scale, s->k_cache[vi], s->v_cache[vi],
            s->kv_cap[vi], batch, s->d_pos, s->stream);
    for (int32_t row = 0; row < batch; row++)
        ifn_launch_relative_attention_gated(
            s->qrgs + (size_t)row * (size_t)lw->w_qrgs.rows, lw->rel_logits_proj, s->k_cache[vi],
            s->v_cache[vi], s->k_scale[vi], s->v_scale[vi],
            v.global ? (uint8_t)s->config.kv_format : 0, s->split_buf,
            half ? NULL : s->attn_gated + (size_t)row * IFN_INKLING_QUERY,
            half ? (unsigned char *)s->attn_gated_h + (size_t)row * IFN_INKLING_QUERY * 2 : NULL,
            s->kv_cap[vi], v.global ? 0 : 1024, 1, positions + row, s->stream);
}
#endif
