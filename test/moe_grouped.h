/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private feasibility path: existing row-aware router/up/down, no new kernels. */
#ifndef IFN_TEST_MOE_GROUPED_H
#define IFN_TEST_MOE_GROUPED_H
#ifdef IFN_BATCH_MOE_PROBE
typedef struct {
    int32_t ids[8];
    float weights[8];
    uint16_t activation[8 * IFN_INKLING_INTERMEDIATE];
    float down[IFN_INKLING_HIDDEN];
} ifn_moe_snapshot;

static int ifn_moe_read(ifn_session *s, ifn_moe_snapshot *out) {
    memset(out, 0, sizeof *out);
    return ifn_cuda_stream_sync(s->stream) ||
           ifn_cuda_memcpy_d2h(out->ids, s->route_ids, sizeof out->ids) ||
           ifn_cuda_memcpy_d2h(out->weights, s->route_w, sizeof out->weights) ||
           ifn_cuda_memcpy_d2h(out->activation, s->moe_act_h, sizeof out->activation) ||
           ifn_cuda_memcpy_d2h(out->down, s->moe_down, sizeof out->down);
}
#endif
static int ifn_batch2_grouped_experts(ifn_session *s, ifn_batch2_trial *t, unsigned visit) {
    unsigned active = 0, sole = 0;
#ifdef IFN_BATCH_SPEC
    int32_t temporal = (int32_t)t->cohort.temporal;
#else
    enum { temporal = 1 };
#endif
    bool compare = false;
#ifdef IFN_BATCH_MOE_PROBE
    ifn_moe_snapshot reference[IFN_BATCH_LANES], actual;
    unsigned mask = 0;
    size_t count = 0;
#endif
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        if (t->lane[i].active) {
            active++;
            sole = i;
#ifdef IFN_BATCH_MOE_PROBE
            mask |= 1u << i;
            count = t->lane[i].count;
            compare |= count == 1 || count == 17 || count == 65 || count == 1025 || count == 2049 ||
                       count == 4097;
#endif
        }
    if (!active)
        return 1;
    if (visit == 0) {
        t->moe_single_steps += active == 1;
        t->moe_group_steps += active > 1;
    }
#ifdef IFN_BATCH_MOE_PROBE
    if (compare)
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            if (!t->lane[i].active)
                continue;
            ifn_batch2_lane_bind(s, t, t->lane[i].history);
            ifn_forward_experts(s, temporal, visit, NULL);
            if (s->status != IFN_OK || ifn_moe_read(s, &reference[i]))
                return 1;
        }
#endif
    /* One active lane has no cross-request weight reuse. Use its original
     * expert path. Probes still force the full-width path to check equivalence. */
    if (active == 1 && !compare) {
        ifn_batch2_lane_bind(s, t, t->lane[sole].history);
        ifn_forward_experts(s, temporal, visit, NULL);
        return s->status != IFN_OK || ifn_cuda_launch_status();
    }
    /* These fields are cohort rows, not the original temporal prefill arena.
     * History/position/rings remain lane-bound in attention and post phases.
     * Always retain the physical width, including inactive rows. */
    ifn_batch2_group_bind(s, t);
    ifn_forward_experts(s, IFN_BATCH_LANES * temporal, visit, NULL);
#ifdef IFN_BATCH_MOE_PROBE
    if (compare) {
        bool pass = true;
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            if (!t->lane[i].active)
                continue;
            ifn_batch2_lane_bind(s, t, t->lane[i].history);
            if (ifn_moe_read(s, &actual))
                return 1;
            const char *field = NULL;
            if (memcmp(reference[i].ids, actual.ids, sizeof actual.ids))
                field = "route_ids";
            else if (memcmp(reference[i].weights, actual.weights, sizeof actual.weights))
                field = "route_weights";
            else if (memcmp(reference[i].activation, actual.activation, sizeof actual.activation))
                field = "expert_activation";
            else if (memcmp(reference[i].down, actual.down, sizeof actual.down))
                field = "expert_down";
            if (field) {
                fprintf(stderr, "MoE mismatch visit=%u lane=%u count=%zu field=%s\n", visit, i,
                        count, field);
                pass = false;
            }
        }
        printf(
            "{\"kind\":\"moe_probe\",\"visit\":%u,\"count\":%zu,\"active_mask\":%u,\"pass\":%s}\n",
            visit, count, mask, pass ? "true" : "false");
        if (!pass)
            return 1;
    }
#endif
    if (active == 1) {
        ifn_batch2_lane_bind(s, t, t->lane[sole].history);
        ifn_forward_experts(s, temporal, visit, NULL);
    }
    return s->status != IFN_OK || ifn_cuda_launch_status();
}
#endif
