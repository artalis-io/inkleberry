/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "batch2_activation.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    ifn_gpu_weights *w = calloc(1, sizeof *w);
    ifn_session *s = calloc(1, sizeof *s);
    assert(w && s);
    w->config.mode = 2;
    s->weights = w;
    s->config = (ifn_session_config)IFN_SESSION_CONFIG_INIT;
    s->config.context_tokens = 64;
    s->config.use_graphs = 0;
    size_t groups = 1024;
    ifn_ar_layout(s, groups);
    assert(s->status == IFN_OK);
    s->capacity = s->offset;
    s->arena = malloc(s->capacity);
    void *other = malloc(s->capacity);
    assert(s->arena && other);
    ifn_ar_layout(s, groups);
    ifn_batch2_inventory v;
    assert(ifn_batch2_inventory_init(s, &v));
    assert(v.bytes < s->capacity);
    void *cache = s->k_cache[0], *scratch = s->hidden;
    ifn_batch2_bind(s, &v, other);
    assert(s->k_cache[0] != cache && s->hidden == scratch);
    assert((unsigned char *)s->k_cache[0] - (unsigned char *)other == (ptrdiff_t)v.k_cache[0]);
    ifn_batch2_bind(s, &v, s->arena);
    assert(s->k_cache[0] == cache);
    ifn_batch2_activation activation;
    assert(ifn_batch2_activation_init(s, &activation, groups));
    assert(activation.begin == v.bytes && activation.bytes < s->capacity);
    float *original_hidden = s->hidden;
    original_hidden[0] = 7;
    void *prefill = s->p_tokens;
    ifn_batch2_activation_bind(s, &activation, other);
    assert(s->hidden != original_hidden && s->p_tokens == prefill && s->arena != other);
    assert((unsigned char *)s->hidden - (unsigned char *)other == (ptrdiff_t)activation.hidden);
    s->hidden[0] = 13;
    ifn_batch2_activation_bind(s, &activation, s->arena);
    assert(s->hidden == original_hidden && s->hidden[0] == 7);
    assert(*(float *)((unsigned char *)other + activation.hidden) == 13);
    ifn_batch2_cohort cohort;
    assert(ifn_batch2_cohort_plan(&cohort, groups));
    assert(cohort.lane[1].hidden - cohort.lane[0].hidden == IFN_INKLING_HIDDEN * 4);
    assert(cohort.lane[1].qrgs - cohort.lane[0].qrgs == 6552 * 4);
    assert(cohort.lane[1].d_next_tokens - cohort.lane[0].d_next_tokens == 4);
    unsigned char *cohort_memory = calloc(1, cohort.bytes);
    assert(cohort_memory);
    for (unsigned lane = 0; lane < IFN_BATCH_LANES; lane++) {
        ifn_batch2_activation_bind(s, &cohort.lane[lane], cohort_memory);
        assert((unsigned char *)s->hidden == cohort_memory + cohort.lane[lane].hidden);
        s->hidden[0] = 100.0f + (float)lane;
    }
    for (unsigned lane = 0; lane < IFN_BATCH_LANES; lane++) {
        assert(*(float *)(cohort_memory + cohort.lane[lane].hidden) == 100.0f + (float)lane);
        if (lane)
            assert(cohort.lane[lane].hidden - cohort.lane[lane - 1].hidden ==
                   IFN_INKLING_HIDDEN * 4);
    }
    /* Independent sequence rows must flatten as [lane][top-k][feature],
     * never as the original eight-token temporal scratch reservation. */
    void *history_before = s->k_cache[0];
    for (unsigned lane = 0; lane < IFN_BATCH_LANES; lane++) {
        ifn_batch2_activation_bind(s, &cohort.lane[lane], cohort_memory);
        for (unsigned k = 0; k < 8; k++) {
            s->route_ids[k] = (int32_t)(lane * 8 + k);
            s->route_w[k] = (float)(lane * 8 + k) / 64.0f;
            ((uint16_t *)s->moe_act_h)[k * IFN_INKLING_INTERMEDIATE] =
                (uint16_t)(100 + lane * 8 + k);
            ((uint16_t *)s->moe_act_h)[(k + 1) * IFN_INKLING_INTERMEDIATE - 1] =
                (uint16_t)(200 + lane * 8 + k);
        }
        s->moe_down[0] = (float)(300 + lane);
        s->moe_down[IFN_INKLING_HIDDEN - 1] = (float)(400 + lane);
    }
    ifn_batch2_activation_bind(s, &cohort.lane[0], cohort_memory);
    for (unsigned lane = 0; lane < IFN_BATCH_LANES; lane++) {
        for (unsigned k = 0; k < 8; k++) {
            assert(s->route_ids[lane * 8 + k] == (int32_t)(lane * 8 + k));
            assert(s->route_w[lane * 8 + k] == (float)(lane * 8 + k) / 64.0f);
            assert(((uint16_t *)s->moe_act_h)[(lane * 8 + k) * IFN_INKLING_INTERMEDIATE] ==
                   (uint16_t)(100 + lane * 8 + k));
            assert(((uint16_t *)s->moe_act_h)[(lane * 8 + k + 1) * IFN_INKLING_INTERMEDIATE - 1] ==
                   (uint16_t)(200 + lane * 8 + k));
        }
        assert(s->moe_down[lane * IFN_INKLING_HIDDEN] == (float)(300 + lane));
        assert(s->moe_down[(lane + 1) * IFN_INKLING_HIDDEN - 1] == (float)(400 + lane));
    }
    assert(s->k_cache[0] == history_before);
    ifn_batch2_activation_bind(s, &activation, s->arena);
    assert(s->hidden == original_hidden && s->hidden[0] == 7);
    free(cohort_memory);
    assert(!ifn_batch2_cohort_plan(&cohort, SIZE_MAX));
    assert(!ifn_batch2_cohort_plan_rows(&cohort, groups, 0));
    assert(!ifn_batch2_cohort_plan_rows(&cohort, groups, 3));
#if IFN_BATCH_LANES <= 4
    assert(ifn_batch2_cohort_plan_rows(&cohort, groups, 2));
    assert(cohort.temporal == 2);
    assert(cohort.lane[1].hidden - cohort.lane[0].hidden == 2 * IFN_INKLING_HIDDEN * 4);
    assert(cohort.lane[1].d_tokens - cohort.lane[0].d_tokens == 8);
    assert(cohort.lane[1].d_next_tokens - cohort.lane[0].d_next_tokens == 8);
    assert(cohort.lane[1].d_pos - cohort.lane[0].d_pos == 256);
    unsigned char *verify_memory = calloc(1, cohort.bytes);
    assert(verify_memory);
    void *history = s->k_cache[0];
    for (unsigned lane = 0; lane < IFN_BATCH_LANES; lane++) {
        ifn_batch2_activation_bind(s, &cohort.lane[lane], verify_memory);
        for (unsigned token = 0; token < 2; token++) {
            s->hidden[token * IFN_INKLING_HIDDEN] = (float)(lane * 2 + token + 1);
            s->d_tokens[token] = (int32_t)(100 + lane * 2 + token);
        }
        assert(s->k_cache[0] == history);
    }
    float *flat = (void *)(verify_memory + cohort.lane[0].hidden);
    int32_t *ids = (void *)(verify_memory + cohort.lane[0].d_tokens);
    for (unsigned row = 0; row < 2 * IFN_BATCH_LANES; row++) {
        assert(flat[row * IFN_INKLING_HIDDEN] == (float)(row + 1));
        assert(ids[row] == (int32_t)(100 + row));
    }
    ifn_batch2_activation_bind(s, &activation, s->arena);
    free(verify_memory);
#else
    assert(!ifn_batch2_cohort_plan_rows(&cohort, groups, 2));
#endif
    s->hidden = (void *)s->p_tokens;
    assert(!ifn_batch2_activation_init(s, &activation, groups));
    s->hidden = original_hidden;
    assert(!ifn_batch2_activation_init(s, &activation, SIZE_MAX));
    s->v_cache[0] = cache;
    assert(!ifn_batch2_inventory_init(s, &v)); /* overlap */
    ifn_ar_layout(s, groups);
    s->k_cache[0] = (unsigned char *)s->arena + s->capacity;
    assert(!ifn_batch2_inventory_init(s, &v)); /* outside history extent */
    ifn_ar_layout(s, groups);
    /* Reject a stale plan even when the supplied arena is still accessible. */
    s->config.context_tokens++;
    assert(!ifn_batch2_inventory_init(s, &v));
    s->config.context_tokens--;
    s->schedule[18] = s->schedule[6];
    assert(!ifn_batch2_inventory_init(s, &v));
    ifn_ar_layout(s, groups);
    s->kv_cap[0] = 0;
    assert(!ifn_batch2_inventory_init(s, &v));
    ifn_ar_layout(s, groups);
    s->k_ring[0] += 64;
    assert(!ifn_batch2_inventory_init(s, &v)); /* unexpected gap/layout drift */
    ifn_ar_layout(s, groups);
    s->prefix.enabled = true;
    assert(!ifn_batch2_inventory_init(s, &v));
    s->prefix.enabled = false;
    s->config.kv_format = IFN_KV_Q4;
    assert(!ifn_batch2_inventory_init(s, &v));
    s->config.kv_format = IFN_KV_FP8;
    s->config.use_graphs = 1;
    assert(!ifn_batch2_inventory_init(s, &v));
    s->config.use_graphs = 0;
    s->capacity--;
    ifn_ar_layout(s, groups);
    assert(s->status == IFN_LIMIT);
    w->config.with_mtp = 1;
    assert(!ifn_batch2_inventory_init(s, &v));
    free(other);
    free(s->arena);
    free(s);
    free(w);
    return 0;
}
