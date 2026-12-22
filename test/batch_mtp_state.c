/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "batch_mtp_state.h"
#include <assert.h>
#include <stdlib.h>

int main(void) {
    ifn_gpu_weights *w = calloc(1, sizeof *w);
    ifn_session *s = calloc(1, sizeof *s);
    assert(w && s);
    w->config.mode = 2;
    w->config.with_mtp = 1;
    s->weights = w;
    s->config = (ifn_session_config)IFN_SESSION_CONFIG_INIT;
    s->config.context_tokens = 64;
    s->config.use_graphs = 0;
    ifn_ar_layout(s, 1024);
    s->capacity = s->offset;
    s->arena = malloc(s->capacity);
    assert(s->arena);
    ifn_ar_layout(s, 1024);
    ifn_batch2_inventory target;
    ifn_batch_mtp_inventory draft;
    assert(!ifn_batch2_inventory_init(s, &target));
    assert(ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    void *child = malloc(target.bytes);
    assert(child);
    void *weights = s->weights, *workspace = s->hidden;
    ifn_batch2_bind(s, &target, child);
    ifn_batch_mtp_bind(s, &draft, child);
    assert(s->weights == weights && s->hidden == workspace);
    assert((unsigned char *)s->ds_k[1] - (unsigned char *)child == (ptrdiff_t)draft.ds_k[1]);
    assert((unsigned char *)s->d_anchor - (unsigned char *)child == (ptrdiff_t)draft.d_anchor);
    assert(!s->ds_ks[0] && !s->ds_vs[2]);
    ifn_batch2_bind(s, &target, s->arena);
    ifn_batch_mtp_bind(s, &draft, s->arena);
    assert(ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    s->kv_cap[5]--;
    assert(!ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    s->kv_cap[5]++;
    s->schedule[18].pass--;
    assert(!ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    s->schedule[18].pass++;
    void *saved = s->ds_k[1];
    s->ds_k[1] = (unsigned char *)s->ds_k[1] + 4;
    assert(!ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    s->ds_k[1] = saved;
    s->d_anchor++;
    assert(!ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    s->d_anchor--;
    s->ds_cap[1]++;
    assert(!ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    s->ds_cap[1]--;
    s->config.use_graphs = 1;
    assert(!ifn_batch_mtp_inventory_init(s, &target, &draft, 1024));
    free(child);
    free(s->arena);
    free(s);
    free(w);
    return 0;
}
