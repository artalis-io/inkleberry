/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "block.h"
#include "projection.h"
#include "round.h"

static ifn_status ifn_nano_shortcut(const ifn_nano_checkpoint *owner, const ifn_nano_block *b,
                                    const ifn_nano_streams *src, ifn_nano_feed *w) {
    const ifn_nano_router *r = &b->router;
    if (!r->gate)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_nano_read(&r->shortcut, src, w->shortcut);
    if (!status)
        status = ifn_cpu_linear(ifn_cpu_bf16_dot, r->gate, 512, w->shortcut, 3072, w->logits);
    if (!status)
        status = ifn_nano_route(w->logits, r->bias, &w->experts);
    if (!status)
        status = ifn_nano_project(ifn_cpu_bf16_dot, r->down, 768, w->shortcut, 3072, w->latent);
    ifn_nano_expert views[10];
    for (size_t i = 0; !status && i < 10; i++)
        status = ifn_nano_bind_expert(owner->shards, 4, b->layer, w->experts.chosen[i], views + i);
    if (!status)
        status = ifn_nano_reduce_bf16(views, w->latent, &w->experts);
    if (!status)
        status = ifn_nano_norm(w->experts.sum, r->norm, 768, w->normalized);
    if (!status)
        status = ifn_nano_project(ifn_cpu_bf16_dot, r->up, 3072, w->normalized, 768, w->routed);
    return status;
}

ifn_status ifn_nano_finish(const ifn_nano_checkpoint *owner, const ifn_nano_block *b,
                           const ifn_nano_streams *src, const float update[3072], ifn_nano_feed *w,
                           ifn_nano_streams *out, bool cancelled) {
    if (!owner || !b || !src || !update || !w || !out)
        return IFN_INVALID_ARGUMENT;
    if (cancelled)
        return IFN_CANCELLED;
    bool moe = b->ffn == 'E';
    if (b->ffn && !moe && b->ffn != '-')
        return IFN_FORMAT;
    ifn_status status = ifn_nano_write(&b->attention, src, update, NULL, &w->mixed);
    if (status)
        return status;
    if (b->ffn) {
        size_t width = moe ? 4096 : 12288;
        if (moe)
            status = ifn_nano_shortcut(owner, b, src, w);
        if (!status)
            status = ifn_nano_read(&b->feed, &w->mixed, w->feed);
        if (!status)
            status = ifn_nano_scaled_linear(&b->w1, w->feed, 3072, w->hidden, width, w->scratch);
        if (status)
            return status;
        for (size_t d = 0; d < width; d++) {
            float x = fmaxf(0, 16 * tanhf(w->hidden[d] / 16));
            w->hidden[d] = ifn_nano_round(x * x);
        }
        status = ifn_nano_scaled_linear(&b->w2, w->hidden, width, w->shared, 3072, w->scratch);
        if (!status)
            status =
                ifn_nano_write(&b->feed, &w->mixed, w->shared, moe ? w->routed : NULL, &w->mixed);
        if (status)
            return status;
    }
    *out = w->mixed;
    return IFN_OK;
}
