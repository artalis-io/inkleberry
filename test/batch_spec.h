/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private B2 greedy verification frontier. No learned draft or sampled-policy claim. */
#ifndef IFN_TEST_BATCH_SPEC_H
#define IFN_TEST_BATCH_SPEC_H
#include "batch_spec_policy.h"

typedef struct {
    int32_t draft, accepted[2], count, anchor, position;
} ifn_spec_device_result;

static int ifn_batch_spec_target(ifn_session *s, ifn_batch2_trial *t, unsigned reverse) {
    const int32_t temporal = (int32_t)t->cohort.temporal;
    if (ifn_cuda_memset_async(t->norm, 0, IFN_BATCH_LANES * 2 * IFN_INKLING_HIDDEN * 4, s->stream))
        return 1;
    if (ifn_batch2_phased_forward(s, t, false, reverse, IFN_BATCH2_GROUP_ALL, true))
        return 1;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        if (!t->lane[i].active)
            continue;
        ifn_batch2_lane_bind(s, t, t->lane[i].history);
        if (ifn_cuda_memcpy_d2d_async(t->norm + t->row_map[i] * temporal * IFN_INKLING_HIDDEN,
                                      s->mlp_normed, temporal * IFN_INKLING_HIDDEN * 4, s->stream))
            return 1;
    }
    ifn_batch2_group_bind(s, t);
    ifn_launch_lm_head_argmax(&s->model.unembed, t->norm, s->d_next_tokens, s->lm_logits,
                              s->lm_blk_val, s->lm_blk_idx, s->d_sample_cfg, s->d_pos, NULL, NULL,
                              NULL, NULL, NULL, 0, (int32_t)(IFN_BATCH_LANES * temporal),
                              s->stream);
    return ifn_cuda_launch_status();
}

#ifdef IFN_BATCH_SPEC_GRAPH
typedef struct {
    ifn_session *session;
    ifn_batch2_trial *trial;
    unsigned reverse;
} ifn_batch_spec_capture;

static int ifn_batch_spec_capture_target(void *context) {
    ifn_batch_spec_capture *c = context;
    size_t single = c->trial->moe_single_steps, group = c->trial->moe_group_steps;
    int failed = ifn_batch_spec_target(c->session, c->trial, c->reverse);
    c->trial->moe_single_steps = single;
    c->trial->moe_group_steps = group;
    return failed;
}

static int ifn_batch_spec_graph(ifn_session *s, ifn_batch2_trial *t, unsigned reverse) {
    if (t->cohort.temporal != 2 || !s->use_mtp || ifn_batch2_attention_inputs(s, t))
        return 1;
    ifn_cohort_graph_key key = {0};
    key.reverse = reverse != 0;
    unsigned active = 0;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        key.rows[i] = t->row_map[i];
        if (!t->lane[i].active)
            continue;
        key.mask |= 1u << i;
        active++;
        ifn_batch2_lane_bind(s, t, t->lane[i].history);
        if (ifn_cuda_memcpy_h2d_async(s->d_tokens, t->lane[i].verify_tokens, 8, s->stream) ||
            ifn_cuda_memcpy_h2d_async(s->d_pos, &t->lane[i].position, 4, s->stream))
            return 1;
    }
    /* This owner always captures temporal=2, fixed grouped profile, MTP commit
     * enabled, greedy head. Mutable inputs remain device data, never graph keys. */
    t->graph_inputs_ready = true;
    ifn_batch_spec_capture context = {s, t, reverse};
    int failed =
        ifn_cohort_graph_run(&t->graphs, s->stream, &key, ifn_batch_spec_capture_target, &context);
    t->graph_inputs_ready = false;
    /* Graph hits have no host binding side effects. Restore the eager return
     * invariant explicitly before reading the grouped head's output. */
    ifn_batch2_group_bind(s, t);
    t->moe_single_steps += active == 1;
    t->moe_group_steps += active > 1;
    return failed;
}
#endif

/* Negative means synchronization/retirement is unproved: retain the GPU owner
 * until this diagnostic process exits. Never continue through another trial. */
static int ifn_spec_trial(ifn_session *s, ifn_batch2_trial *t, unsigned pair, unsigned temporal,
                          unsigned proposal, unsigned reverse, int cancel, bool capture) {
    bool graph_trial = false;
    size_t graph_captures = 0, graph_launches = 0;
#ifdef IFN_BATCH_SPEC_GRAPH
    graph_trial = !capture && temporal == 2 && (!ifn_spec_timing || ifn_spec_slot == 1);
    graph_captures = t->graphs.captures;
    graph_launches = t->graphs.launches;
#endif
    ifn_batch2_cohort layout;
    if (!ifn_batch2_cohort_plan_rows(&layout, ifn_sizeof_expert_groups(), temporal))
        return 1;
    t->cohort = layout;
    size_t max_bytes = 0;
    ifn_batch2_cohort maximum;
    if (!ifn_batch2_cohort_plan_rows(&maximum, ifn_sizeof_expert_groups(), 2))
        return 1;
    max_bytes = maximum.bytes;
    int failed = ifn_cuda_memset_async(t->cohort_arena, 0xa5, max_bytes, s->stream) != 0;
    ifn_lookup *lookup = calloc(IFN_BATCH_LANES, sizeof *lookup);
    ifn_spec_device_result *device = NULL;
    if (!lookup || ifn_cuda_malloc((void **)&device, IFN_BATCH_LANES * sizeof *device))
        failed = 1;
    if (!failed && ifn_cuda_memset_async(device, 0, IFN_BATCH_LANES * sizeof *device, s->stream))
        failed = 1;
    ifn_cuda_c_sample_config sample = {0};
    sample.top_p = 1;
#ifdef IFN_BATCH_SPEC_TRACE
    sample.inv_temp = -1; /* Existing greedy head, additionally materialize logits. */
    if (pair == 0 && (capture || (temporal == 2 && proposal == 0 && !reverse && cancel == -1)) &&
        ifn_spec_trace_open(temporal))
        failed = 1;
#endif
    bool owned = false;
    for (unsigned i = 0; i < IFN_BATCH_LANES && !failed; i++) {
        t->row_map[i] = reverse ? IFN_BATCH_LANES - 1 - i : i;
        ifn_batch2_lane_bind(s, t, s->arena);
        if (ifn_batch2_generate(s, &t->lane[i], false) ||
            ifn_cuda_memcpy_d2d_async(t->lane[i].history, s->arena, t->inventory.bytes,
                                      s->stream) ||
            ifn_batch2_cohort_clear(s, &t->cohort, t->cohort_arena, t->row_map[i]) ||
            ifn_cuda_memcpy_d2d_async(
                (unsigned char *)t->cohort_arena + t->cohort.lane[t->row_map[i]].d_loopcd_cfg,
                s->d_loopcd_cfg, sizeof(ifn_cuda_c_loop_cd_config), s->stream)) {
            failed = 1;
            break;
        }
        ifn_batch2_lane_bind(s, t, t->lane[i].history);
        if (ifn_cuda_memcpy_h2d_async(s->d_sample_cfg, &sample, sizeof sample, s->stream)) {
            failed = 1;
            break;
        }
        ifn_lookup_reset(&lookup[i]);
        for (size_t j = 0; j < t->lane[i].tokens; j++)
            ifn_lookup_push(&lookup[i], t->lane[i].prompt[j]);
        ifn_lookup_push(&lookup[i], t->lane[i].token);
    }
    if (ifn_cuda_stream_sync(s->stream)) {
        free(lookup);
        return -1;
    }
#ifdef IFN_BATCH_MTP
    if (ifn_spec_timing && temporal == 1 && !capture)
        s->use_mtp = false;
#endif
    if (!failed) {
        if (atomic_flag_test_and_set_explicit(&s->busy, memory_order_acquire))
            failed = 1;
        else
            owned = true;
    }
    unsigned steps = 0;
    size_t offered = 0, accepted = 0, hits = 0, emitted = 0, draft_checks = 0;
    uint64_t before = ifn_host_now_ns();
    while (!failed && ifn_batch2_any_active(t)) {
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            ifn_batch2_lane *lane = &t->lane[i];
            if ((int)i == cancel && lane->count >= IFN_BATCH2_CANCEL_AT && lane->active) {
                if (ifn_batch2_cohort_clear(s, &t->cohort, t->cohort_arena, t->row_map[i])) {
                    failed = 1;
                    break;
                }
                lane->active = false;
            }
            if (!lane->active)
                continue;
            if (lane->position > IFN_BATCH2_CONTEXT - (int32_t)temporal) {
                failed = 1;
                break;
            }
            int32_t draft = 0, proposals[7];
#ifdef IFN_BATCH_MTP
            if (capture || proposal == 4) {
                ifn_batch2_lane_bind(s, t, lane->history);
                if (ifn_cuda_memcpy_h2d_async(s->d_anchor, &lane->token, 4, s->stream) ||
                    ifn_cuda_memcpy_h2d_async(s->d_pos, &lane->position, 4, s->stream)) {
                    failed = 1;
                    break;
                }
                ifn_spec_draft(s, 1, NULL);
                if (s->status != IFN_OK ||
                    ifn_cuda_memcpy_d2h_async(&lane->verify_tokens[1], s->d_drafts, 4, s->stream) ||
                    ifn_cuda_stream_sync(s->stream)) {
                    free(lookup);
                    return -1;
                }
                draft = lane->verify_tokens[1];
                draft_checks++;
                if (capture)
                    lane->draft_expected[lane->count] = draft;
                else if (lane->count >= lane->expected_count ||
                         draft != lane->draft_expected[lane->count]) {
                    fprintf(stderr, "draft-state mismatch pair=%u lane=%u count=%zu\n", pair, i,
                            lane->count);
                    failed = 1;
                    break;
                }
            }
#endif
            if (temporal == 2) {
                offered++;
#ifdef IFN_BATCH_MTP
                if (proposal == 4) {
                    /* Already proposed and checked against independent AR prefix state. */
                } else
#endif
                    if (proposal == 3) {
                    if (ifn_lookup_match(&lookup[i], proposals)) {
                        draft = proposals[0];
                        hits++;
                    }
                } else {
                    draft = lane->expected[lane->count];
                    if (proposal == 1 || (proposal == 2 && ((steps + i) & 1)))
                        draft = (draft + 1) % IFN_INKLING_VOCAB;
                }
            }
            lane->verify_tokens[0] = lane->token;
            lane->verify_tokens[1] = draft;
        }
        if (failed || !ifn_batch2_any_active(t))
            break;
#ifdef IFN_BATCH_SPEC_TRACE
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            ifn_spec_trace_count[i] = t->lane[i].count;
#endif
#ifdef IFN_BATCH_SPEC_GRAPH
        int target_status = graph_trial ? ifn_batch_spec_graph(s, t, reverse)
                                        : ifn_batch_spec_target(s, t, reverse);
#else
        int target_status = ifn_batch_spec_target(s, t, reverse);
#endif
        if (target_status) {
            failed = 1;
            break;
        }
#ifdef IFN_BATCH_SPEC_TRACE
        ifn_spec_trace_write(s, IFN_BATCH_LANES * temporal, 48, "logits", s->lm_logits,
                             IFN_INKLING_VOCAB, 4, "f32");
#endif
        int32_t predictions[2 * IFN_BATCH_LANES] = {0};
        if (ifn_cuda_launch_status() ||
            ifn_cuda_memcpy_d2h_async(predictions, s->d_next_tokens, IFN_BATCH_LANES * temporal * 4,
                                      s->stream))
            failed = 1;
        for (unsigned i = 0; i < IFN_BATCH_LANES && !failed; i++) {
            if (!t->lane[i].active)
                continue;
            ifn_batch2_lane_bind(s, t, t->lane[i].history);
            if (ifn_cuda_memcpy_h2d_async(&device[i].draft, &t->lane[i].verify_tokens[1], 4,
                                          s->stream)) {
                failed = 1;
                break;
            }
            ifn_launch_spec_verify(s->d_next_tokens, &device[i].draft, (int32_t)temporal,
                                   device[i].accepted, &device[i].count, s->d_pos,
                                   &device[i].anchor, s->stream);
            if (ifn_cuda_memcpy_d2d_async(&device[i].position, s->d_pos, 4, s->stream))
                failed = 1;
        }
        ifn_spec_device_result actual[IFN_BATCH_LANES] = {{0}};
        if (ifn_cuda_launch_status() ||
            ifn_cuda_memcpy_d2h_async(actual, device, sizeof actual, s->stream))
            failed = 1;
        if (ifn_cuda_stream_sync(s->stream)) {
            free(lookup);
            return -1;
        }
        for (unsigned i = 0; i < IFN_BATCH_LANES && !failed; i++) {
            ifn_batch2_lane *lane = &t->lane[i];
            if (!lane->active)
                continue;
            size_t remaining = IFN_BATCH2_OUTPUT - lane->count;
            if ((int)i == cancel && remaining > IFN_BATCH2_CANCEL_AT - lane->count)
                remaining = IFN_BATCH2_CANCEL_AT - lane->count;
            ifn_spec_result result;
            int32_t *pred = predictions + t->row_map[i] * temporal;
            if (!ifn_spec_result_plan(IFN_INKLING_VOCAB, 200006, pred, lane->verify_tokens[1],
                                      temporal, remaining, false, &result) ||
                actual[i].count != (int32_t)result.verified ||
                actual[i].position != lane->position + (int32_t)result.verified ||
                actual[i].anchor != pred[result.verified - 1] ||
                memcmp(actual[i].accepted, pred, result.verified * 4)) {
                failed = 1;
                break;
            }
            accepted += result.verified - 1;
            for (unsigned j = 0; j < result.emitted; j++) {
                int32_t token = result.tokens[j];
                if (!capture &&
                    (lane->count >= lane->expected_count || token != lane->expected[lane->count])) {
                    fprintf(stderr,
                            "spec mismatch pair=%u lane=%u token=%zu width=%u policy=%u "
                            "expected=%d actual=%d row=%u position=%d\n",
                            pair, i, lane->count, temporal, proposal,
                            lane->count < lane->expected_count ? lane->expected[lane->count] : -1,
                            token, j, lane->position);
                    failed = 1;
                    break;
                }
                lane->output[lane->count++] = lane->token = token;
                lane->token_times[lane->count - 1] = ifn_host_now_ns();
                lane->time_count = lane->count;
                ifn_lookup_push(&lookup[i], token);
                emitted++;
            }
            lane->position += (int32_t)result.emitted;
            if (lane->token == 200006 || lane->count == IFN_BATCH2_OUTPUT) {
                lane->active = false;
                if (ifn_batch2_cohort_clear(s, &t->cohort, t->cohort_arena, t->row_map[i]))
                    failed = 1;
            }
        }
        steps++;
    }
    uint64_t elapsed = ifn_host_now_ns() - before;
#ifdef IFN_BATCH_SPEC_GRAPH
    graph_captures = t->graphs.captures - graph_captures;
    graph_launches = t->graphs.launches - graph_launches;
#endif
    for (unsigned i = 0; i < IFN_BATCH_LANES && !failed; i++) {
        ifn_batch2_lane *lane = &t->lane[i];
        if (capture) {
            lane->expected_count = lane->count;
            memcpy(lane->expected, lane->output, lane->count * 4);
        } else {
            size_t expected = lane->expected_count;
            if ((int)i == cancel && expected > IFN_BATCH2_CANCEL_AT)
                expected = IFN_BATCH2_CANCEL_AT;
            failed |= lane->count != expected;
        }
    }
    if (ifn_batch2_cohort_guards(s, &t->cohort, t->cohort_arena))
        failed = 1;
    ifn_batch2_lane_bind(s, t, s->arena);
    if (ifn_cuda_stream_sync(s->stream) || (device && ifn_cuda_free(device))) {
        free(lookup);
        return -1;
    }
    if (owned)
        atomic_flag_clear_explicit(&s->busy, memory_order_release);
#ifdef IFN_BATCH_SPEC_ROW_ATTN
    const char *row_attention = "true";
#else
    const char *row_attention = "false";
#endif
    printf("{\"graphs\":%s,\"graph_captures\":%zu,\"graph_launches\":%zu,\"row_attention\":%s,"
           "\"kind\":\"spec_trial\",\"pair\":%u,\"temporal\":%u,\"proposal\":%u,"
           "\"reverse\":%u,\"cancel_lane\":%d,\"capture\":%s,\"steps\":%u,\"offered\":%zu,"
           "\"accepted\":%zu,\"lookup_hits\":%zu,\"emitted\":%zu,\"draft_checks\":%zu,"
           "\"decode_ns\":%llu,\"round\":%d,\"slot\":%d,\"counts\":[",
           graph_trial ? "true" : "false", graph_captures, graph_launches, row_attention, pair,
           temporal, proposal, reverse, cancel, capture ? "true" : "false", steps, offered,
           accepted, hits, emitted, draft_checks, (unsigned long long)elapsed, ifn_spec_round,
           ifn_spec_slot);
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        printf("%s%zu", i ? "," : "", t->lane[i].count);
    printf("],\"pass\":%s,\"tokens\":[", failed ? "false" : "true");
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        printf("%s[", i ? "," : "");
        for (size_t j = 0; j < t->lane[i].count; j++)
            printf("%s%d", j ? "," : "", t->lane[i].output[j]);
        printf("]");
    }
    printf("],\"times\":[");
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        printf("%s[", i ? "," : "");
        for (size_t j = 0; j < t->lane[i].count; j++)
            printf("%s%llu", j ? "," : "", (unsigned long long)t->lane[i].token_times[j]);
        printf("]");
    }
    printf("]}\n");
    fflush(stdout);
    free(lookup);
#ifdef IFN_BATCH_SPEC_TRACE
    failed |= ifn_spec_trace_close();
#endif
    return failed;
}

static int ifn_spec_pair(ifn_session *s, ifn_batch2_trial *t, unsigned pair) {
    int32_t legacy[IFN_BATCH_LANES][IFN_BATCH2_OUTPUT];
    size_t counts[IFN_BATCH_LANES];
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        counts[i] = t->lane[i].expected_count;
        memcpy(legacy[i], t->lane[i].expected, counts[i] * 4);
    }
    int rc = ifn_spec_trial(s, t, pair, 1, 0, 0, -1, true);
    if (rc)
        return rc;
    unsigned policies = 4;
#ifdef IFN_BATCH_MTP
    policies = 5;
#endif
    if (ifn_spec_timing) {
#ifdef IFN_BATCH_SPEC_GRAPH
        const int rounds = 8; /* Warm both lane orders before six measured blocks. */
#else
        const int rounds = 7;
#endif
        for (int rep = 0; rep < rounds; rep++)
            for (int slot = 0; slot < 3; slot++) {
                ifn_spec_round = rep;
                ifn_spec_slot = slot;
#ifdef IFN_BATCH_SPEC_GRAPH
                rc = ifn_spec_trial(s, t, pair, 2, 4,
#else
                rc = ifn_spec_trial(s, t, pair, slot == 1 ? 2 : 1, slot == 1 ? 4 : 0,
#endif
                                    (unsigned)rep % 2, -1, false);
                if (rc)
                    return rc;
            }
        ifn_spec_round = ifn_spec_slot = -1;
    } else
        for (unsigned order = 0; order < 2; order++)
            for (unsigned policy = 0; policy < policies; policy++)
                for (int cancel = -1; cancel < IFN_BATCH_LANES; cancel++) {
                    rc = ifn_spec_trial(s, t, pair, 2, policy, order, cancel, false);
                    if (rc)
                        return rc;
                }
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        int32_t output[IFN_BATCH2_OUTPUT];
        ifn_generate_stats stats = {0};
        if (ifn_session_generate(s, t->lane[i].prompt, t->lane[i].tokens, IFN_BATCH2_OUTPUT, output,
                                 IFN_BATCH2_OUTPUT, NULL, NULL, &stats) ||
            stats.generated_tokens != counts[i] || memcmp(output, legacy[i], counts[i] * 4))
            return 1;
    }
    return 0;
}
#endif
