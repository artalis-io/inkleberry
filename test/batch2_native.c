/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Experimental B=2 AR feasibility. One loaded model, one executor, private
 * histories, unchanged forward driver. Only the LM head is grouped initially.
 * This is not a provider extension or a general batching implementation. */
#include "batch2_activation.h"
#include "engine_forward_phases.h"
#ifdef IFN_BATCH_MTP
#include "batch_mtp_state.h"
#endif
static bool ifn_batch2_phase_reference, ifn_batch2_cohort_layout, ifn_batch2_mma_profile;
static bool ifn_batch2_teacher_forced;
#ifdef IFN_BATCH_SPEC
static bool ifn_spec_timing;
static int ifn_spec_round = -1, ifn_spec_slot = -1;
#endif
#ifdef IFN_BATCH_GRAPH
#include "cohort_graph.h"
#endif

enum {
    IFN_BATCH2_GROUP_QKV = 1,
    IFN_BATCH2_GROUP_DENSE,
    IFN_BATCH2_GROUP_ALL,
    IFN_BATCH2_GROUP_CONTROLLERS,
    IFN_BATCH2_GROUP_OUTPUT,
    IFN_BATCH2_GROUP_OUTPUT_CONTROLLERS,
    IFN_BATCH2_GROUP_EXACT
};

static unsigned ifn_batch2_group_level;
static bool ifn_batch2_diagnostics, ifn_batch2_output_diagnostics, ifn_batch2_projection_captured;
#include "benchmark_prompts.h"
#include "host_clock.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef IFN_BATCH_SPEC_TRACE
#include "batch_spec_trace.h"
#endif

#ifdef IFN_MOE_OBSERVER
#include "moe_observer.h"
#define IFN_MOE_LANE(i) (ifn_moe_lane = (i))
#else
#define IFN_MOE_LANE(i) ((void)0)
#endif

#ifdef IFN_BATCH2_PROFILE
#include <cuda_profiler_api.h>
static bool ifn_batch2_profile_capture;

enum { IFN_BATCH2_PROFILE_SKIP = 16, IFN_BATCH2_PROFILE_STEPS = 8 };
#endif

#ifdef IFN_BATCH2_ROUTE_TRACE
static unsigned ifn_batch2_route_lane;
static uint64_t ifn_batch2_route_seen[2];
static int32_t ifn_batch2_route_ids[2][IFN_INKLING_VISITS][8];
static bool ifn_batch2_route_failed, ifn_batch2_route_collecting;

/* Routing-only diagnostic: synchronization perturbs timing deliberately.
 * Never link this callback into the performance/profiling variant. */
void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    (void)data;
    (void)width;
    if (!ifn_batch2_route_collecting || strcmp(stage, "router_weights"))
        return;
    if (batch != 1 || visit >= IFN_INKLING_VISITS || ifn_batch2_route_lane >= 2 ||
        (ifn_batch2_route_seen[ifn_batch2_route_lane] & (UINT64_C(1) << visit))) {
        ifn_batch2_route_failed = true;
        return;
    }
    if (ifn_cuda_stream_sync(s->stream) ||
        ifn_cuda_memcpy_d2h(ifn_batch2_route_ids[ifn_batch2_route_lane][visit], s->route_ids,
                            8 * 4)) {
        ifn_batch2_route_failed = true;
        return;
    }
    ifn_batch2_route_seen[ifn_batch2_route_lane] |= UINT64_C(1) << visit;
}

static int ifn_batch2_route_report(unsigned step) {
    const uint64_t all = (UINT64_C(1) << IFN_INKLING_VISITS) - 1;
    if (ifn_batch2_route_failed || ifn_batch2_route_seen[0] != all ||
        ifn_batch2_route_seen[1] != all)
        return 1;
    unsigned histogram[9] = {0}, shared = 0;
    for (unsigned v = 0; v < IFN_INKLING_VISITS; v++) {
        unsigned intersection = 0;
        for (unsigned lane = 0; lane < 2; lane++)
            for (unsigned j = 0; j < 8; j++) {
                int32_t id = ifn_batch2_route_ids[lane][v][j];
                if (id < 0 || id >= IFN_INKLING_EXPERTS)
                    return 1;
                for (unsigned k = 0; k < j; k++)
                    if (id == ifn_batch2_route_ids[lane][v][k])
                        return 1;
            }
        for (unsigned j = 0; j < 8; j++)
            for (unsigned k = 0; k < 8; k++)
                intersection += ifn_batch2_route_ids[0][v][j] == ifn_batch2_route_ids[1][v][k];
        histogram[intersection]++;
        shared += intersection;
    }
    printf("{\"kind\":\"routing_overlap\",\"step\":%u,\"visits\":48,\"shared_experts\":%u,"
           "\"expert_union\":%u,\"histogram\":[%u,%u,%u,%u,%u,%u,%u,%u,%u]}\n",
           step, shared, 48 * 16 - shared, histogram[0], histogram[1], histogram[2], histogram[3],
           histogram[4], histogram[5], histogram[6], histogram[7], histogram[8]);
    return 0;
}
#endif

#ifdef IFN_BATCH_LONG
#define IFN_BATCH2_OUTPUT 8192
#define IFN_BATCH2_CANCEL_AT 1024
#elif defined(IFN_BATCH2_TASKS)
#define IFN_BATCH2_OUTPUT 2048
#else
#define IFN_BATCH2_OUTPUT 96
#endif
#ifndef IFN_BATCH2_CANCEL_AT
#define IFN_BATCH2_CANCEL_AT 4
#endif
enum { IFN_BATCH2_CONTEXT = 32768 };

typedef struct {
    int32_t prompt[IFN_BATCH2_CONTEXT], expected[IFN_BATCH2_OUTPUT], output[IFN_BATCH2_OUTPUT];
    size_t tokens, expected_count, count;
    int32_t position, token;
#ifdef IFN_BATCH_SPEC
    int32_t verify_tokens[2];
#ifdef IFN_BATCH_MTP
    int32_t draft_expected[IFN_BATCH2_OUTPUT];
#endif
#endif
    void *history;
    bool active;
#if defined(IFN_BATCH2_TASKS) || defined(IFN_BATCH_QUEUE)
    uint64_t token_times[IFN_BATCH2_OUTPUT];
    size_t time_count;
#endif
} ifn_batch2_lane;

typedef struct {
    ifn_batch2_inventory inventory;
#ifdef IFN_BATCH_MTP
    ifn_batch_mtp_inventory mtp;
#endif
    ifn_batch2_activation activation;
    ifn_batch2_cohort cohort;
    void *cohort_arena;
    unsigned row_map[IFN_BATCH_LANES], mismatch_lane, mismatch_index;
    int solo_lane;
    bool capture_profile;
#ifdef IFN_BATCH_MOE
    size_t moe_single_steps, moe_group_steps;
#endif
    ifn_batch2_lane lane[IFN_BATCH_LANES];
    float *norm;
#ifdef IFN_BATCH_SPEC_ROW_ATTN
    int32_t *attention_positions;
    int32_t host_attention_positions[IFN_BATCH_LANES][2];
#endif
#ifdef IFN_BATCH_GRAPH
    ifn_cohort_graph_cache graphs;
    bool graph_inputs_ready;
    uint64_t graph_prepare_ns;
#endif
} ifn_batch2_trial;

#if defined(IFN_BATCH2_TASKS) || defined(IFN_BATCH_QUEUE)
#include "batch2_token_clock.h"
#endif
#ifdef IFN_BATCH2_TASKS
#include "batch2_tasks.h"
#endif

static int ifn_batch2_generate(ifn_session *s, ifn_batch2_lane *lane, bool baseline) {
    ifn_generate_stats stats = {0};
    int32_t first = -1;
    ifn_token_callback callback = NULL;
    void *context = NULL;
#if defined(IFN_BATCH2_TASKS) || defined(IFN_BATCH_QUEUE)
    lane->time_count = 0;
    callback = ifn_batch2_task_clock;
    context = lane;
#endif
    ifn_status rc;
#ifdef IFN_BATCH_MTP
    if (!baseline) {
        ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
        options.draft_tokens = 1;
        ifn_decode_stats detail = {0};
        rc = ifn_session_generate_ex(s, lane->prompt, lane->tokens, 1, &options, &first, 1,
                                     callback, context, &detail);
        stats = detail.generation;
    } else
#endif
        rc = ifn_session_generate(s, lane->prompt, lane->tokens, baseline ? IFN_BATCH2_OUTPUT : 1,
                                  baseline ? lane->expected : &first,
                                  baseline ? IFN_BATCH2_OUTPUT : 1, callback, context, &stats);
    if (rc != IFN_OK || !stats.generated_tokens)
        return 1;
    if (baseline)
        lane->expected_count = stats.generated_tokens;
    else {
        lane->count = 1;
        lane->output[0] = lane->token = first;
        lane->position = s->position;
        lane->active = first != 200006;
    }
    return 0;
}

/* CUDA events bracket real grouped/serial head execution, outside the
 * end-to-end measured blocks. Both controls see the same resident inputs. */
static int ifn_batch2_head_timings(ifn_session *s, const float *norm) {
    void *begin = NULL, *end = NULL;
    int failed = ifn_cuda_event_create(&begin, 0) != 0;
    if (!failed && ifn_cuda_event_create(&end, 0))
        failed = 1;
    for (unsigned rep = 0; rep < 11 && !failed; rep++) {
        float ms[3] = {0};
        for (unsigned block = 0; block < 3 && !failed; block++) {
            if (ifn_cuda_event_record(begin, s->stream)) {
                failed = 1;
                break;
            }
            unsigned width = block == 1 ? 2 : 1;
            for (unsigned row = 0; row < 2; row += width)
                ifn_launch_lm_head_argmax(&s->model.unembed, norm + row * IFN_INKLING_HIDDEN,
                                          s->d_next_tokens, s->lm_logits, s->lm_blk_val,
                                          s->lm_blk_idx, s->d_sample_cfg, s->d_pos, NULL, NULL,
                                          NULL, NULL, NULL, 0, (int32_t)width, s->stream);
            if (ifn_cuda_launch_status() || ifn_cuda_event_record(end, s->stream) ||
                ifn_cuda_event_sync(end) || ifn_cuda_event_elapsed_ms(&ms[block], begin, end))
                failed = 1;
        }
        if (!failed)
            printf("{\"kind\":\"head_timing\",\"repetition\":%u,\"control_before_ms\":%.9g,"
                   "\"candidate_ms\":%.9g,\"control_after_ms\":%.9g}\n",
                   rep, (double)ms[0], (double)ms[1], (double)ms[2]);
    }
    if (end && ifn_cuda_event_destroy(end))
        failed = 1;
    if (begin && ifn_cuda_event_destroy(begin))
        failed = 1;
    return failed;
}

/* Untimed diagnostic blocks only: identical final-normalized rows through
 * B=1 and B=2 heads, with full post-softcap logits. No tolerance or golden edits. */
static int ifn_batch2_head_probe(ifn_session *s, const float *norm) {
    size_t bytes = (size_t)IFN_INKLING_VOCAB * sizeof(float);
    float *logits = malloc(4 * bytes);
    if (!logits)
        return 1;
    int failed = ifn_cuda_stream_sync(s->stream) != 0;
    ifn_cuda_c_sample_config sample = {0};
    sample.inv_temp = -1;
    sample.top_p = 1;
    if (!failed && ifn_cuda_memcpy_h2d(s->d_sample_cfg, &sample, sizeof sample))
        failed = 1;
    int32_t serial[2] = {-1, -1}, grouped[2] = {-1, -1};
    for (unsigned i = 0; i < 2 && !failed; i++) {
        ifn_launch_lm_head_argmax(&s->model.unembed, norm + i * IFN_INKLING_HIDDEN,
                                  s->d_next_tokens, s->lm_logits, s->lm_blk_val, s->lm_blk_idx,
                                  s->d_sample_cfg, s->d_pos, NULL, NULL, NULL, NULL, NULL, 0, 1,
                                  s->stream);
        if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream) ||
            ifn_cuda_memcpy_d2h(logits + i * IFN_INKLING_VOCAB, s->lm_logits, bytes) ||
            ifn_cuda_memcpy_d2h(&serial[i], s->d_next_tokens, 4))
            failed = 1;
    }
    if (!failed) {
        ifn_launch_lm_head_argmax(&s->model.unembed, norm, s->d_next_tokens, s->lm_logits,
                                  s->lm_blk_val, s->lm_blk_idx, s->d_sample_cfg, s->d_pos, NULL,
                                  NULL, NULL, NULL, NULL, 0, 2, s->stream);
        if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream) ||
            ifn_cuda_memcpy_d2h(logits + 2 * IFN_INKLING_VOCAB, s->lm_logits, 2 * bytes) ||
            ifn_cuda_memcpy_d2h(grouped, s->d_next_tokens, sizeof grouped))
            failed = 1;
    }
    float maximum = 0;
    size_t differing = 0;
    if (!failed) {
        for (size_t i = 0; i < 2 * IFN_INKLING_VOCAB; i++) {
            float a = logits[i], b = logits[2 * IFN_INKLING_VOCAB + i];
            if (!isfinite(a) || !isfinite(b)) {
                failed = 1;
                break;
            }
            float delta = fabsf(a - b);
            if (delta > maximum)
                maximum = delta;
            differing += delta != 0;
        }
        if (memcmp(serial, grouped, sizeof serial))
            failed = 1;
    }
    sample.inv_temp = 0;
    if (ifn_cuda_memcpy_h2d(s->d_sample_cfg, &sample, sizeof sample))
        failed = 1;
    printf("{\"kind\":\"head_logits\",\"differing\":%zu,\"max_abs\":%.9g,\"argmax_equal\":%s,"
           "\"pass\":%s}\n",
           differing, (double)maximum, memcmp(serial, grouped, sizeof serial) ? "false" : "true",
           failed ? "false" : "true");
    free(logits);
    return failed;
}

#include "batch2_diagnostics.h"

static void ifn_batch2_lane_bind(ifn_session *s, ifn_batch2_trial *t, void *base) {
#ifdef IFN_BATCH_SPEC_TRACE
    ifn_spec_trace_lane = -2;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        if (base == t->lane[i].history)
            ifn_spec_trace_lane = (int)i;
#endif
    ifn_batch2_bind(s, &t->inventory, base);
#ifdef IFN_BATCH_MTP
    ifn_batch_mtp_bind(s, &t->mtp, base);
#endif
    if (ifn_batch2_cohort_layout && base != s->arena) {
        unsigned lane = 0;
        while (lane < IFN_BATCH_LANES && base != t->lane[lane].history)
            lane++;
        if (lane == IFN_BATCH_LANES) {
            s->status = IFN_INVALID_ARGUMENT;
            return;
        }
        ifn_batch2_activation_bind(s, &t->cohort.lane[t->row_map[lane]], t->cohort_arena);
    } else if (ifn_batch2_phase_reference)
        ifn_batch2_activation_bind(s, &t->activation, base);
}

/* Grouped stateless operators always address physical row zero. History
 * bindings are irrelevant to these operators and are never passed to them. */
static void ifn_batch2_group_bind(ifn_session *s, ifn_batch2_trial *t) {
#ifdef IFN_BATCH_SPEC_TRACE
    ifn_spec_trace_lane = -1;
#endif
    ifn_batch2_activation_bind(s, &t->cohort.lane[0], t->cohort_arena);
}

#ifdef IFN_BATCH_MOE
#include "moe_grouped.h"
#endif

/* One executor, explicit phase calls, no callback/interpreter in singleton code. */
#ifdef IFN_BATCH2_EXACT_DENSE
int ifn_batch2_exact_linear(const ifn_cuda_c_linear_weight *, const void *, float *, void *);
#endif

#ifdef IFN_BATCH_SPEC_ROW_ATTN
#include "batch_spec_attention.h"
#endif

static int ifn_batch2_phased_forward(ifn_session *s, ifn_batch2_trial *t, bool lm, unsigned reverse,
                                     unsigned group_level, bool grouped_experts) {
    (void)grouped_experts;
#ifdef IFN_BATCH_SPEC
    const int32_t temporal = (int32_t)t->cohort.temporal;
#else
    enum { temporal = 1 };
#endif
    const int32_t rows = IFN_BATCH_LANES * temporal;
    bool qkv = group_level == IFN_BATCH2_GROUP_EXACT || group_level == IFN_BATCH2_GROUP_QKV ||
               group_level == IFN_BATCH2_GROUP_DENSE || group_level == IFN_BATCH2_GROUP_ALL;
    bool output = group_level == IFN_BATCH2_GROUP_EXACT || group_level == IFN_BATCH2_GROUP_DENSE ||
                  group_level == IFN_BATCH2_GROUP_ALL || group_level == IFN_BATCH2_GROUP_OUTPUT ||
                  group_level == IFN_BATCH2_GROUP_OUTPUT_CONTROLLERS;
    bool controllers = group_level == IFN_BATCH2_GROUP_EXACT ||
                       group_level == IFN_BATCH2_GROUP_ALL ||
                       group_level == IFN_BATCH2_GROUP_CONTROLLERS ||
                       group_level == IFN_BATCH2_GROUP_OUTPUT_CONTROLLERS;
#ifdef IFN_BATCH_SPEC_ROW_ATTN
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        for (unsigned row = 0; row < 2; row++)
            t->host_attention_positions[i][row] = t->lane[i].position + (int32_t)row;
    if (ifn_cuda_memcpy_h2d_async(t->attention_positions, t->host_attention_positions,
                                  sizeof t->host_attention_positions, s->stream))
        return 1;
#endif
    ifn_forward_state states[IFN_BATCH_LANES];
    for (unsigned j = 0; j < IFN_BATCH_LANES; j++) {
        unsigned i = reverse ? IFN_BATCH_LANES - 1 - j : j;
        ifn_batch2_lane *lane = &t->lane[i];
        if (!lane->active)
            continue;
        ifn_batch2_lane_bind(s, t, lane->history);
        const int32_t *tokens = &lane->token;
#ifdef IFN_BATCH_SPEC
        tokens = lane->verify_tokens;
#endif
#ifdef IFN_BATCH_GRAPH
        if (!t->graph_inputs_ready)
#endif
            if (ifn_cuda_memcpy_h2d_async(s->d_tokens, tokens, (size_t)temporal * 4, s->stream) ||
                ifn_cuda_memcpy_h2d_async(s->d_pos, &lane->position, 4, s->stream))
                return 1;
        ifn_forward_begin(s, temporal, &states[i]);
    }
    for (unsigned vi = 0; vi < IFN_INKLING_VISITS; vi++) {
#define IFN_BATCH2_PHASE(name)                                                                     \
    for (unsigned j = 0; j < IFN_BATCH_LANES; j++) {                                               \
        unsigned i = reverse ? IFN_BATCH_LANES - 1 - j : j;                                        \
        if (!t->lane[i].active)                                                                    \
            continue;                                                                              \
        ifn_batch2_lane_bind(s, t, t->lane[i].history);                                            \
        IFN_MOE_LANE(i);                                                                           \
        ifn_forward_##name(s, temporal, vi, &states[i]);                                           \
    }
        if (ifn_batch2_cohort_layout) {
            unsigned anchor = 0;
            while (anchor < IFN_BATCH_LANES && !t->lane[anchor].active)
                anchor++;
            if (anchor == IFN_BATCH_LANES)
                return 1;
            for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
                if (t->lane[i].active && states[i].prior != states[anchor].prior)
                    return 1;
            IFN_BATCH2_PHASE(input_norm)
            if (controllers) {
                ifn_batch2_group_bind(s, t);
                ifn_forward_input_controller(s, rows, vi, &states[anchor]);
            } else {
                IFN_BATCH2_PHASE(input_controller)
            }
            if (qkv) {
                ifn_batch2_group_bind(s, t);
#ifdef IFN_BATCH2_EXACT_DENSE
                if (group_level == IFN_BATCH2_GROUP_EXACT) {
                    const ifn_layer *lw = &s->model.layers[s->schedule[vi].layer];
                    bool distinct =
                        s->schedule[vi].global || (s->schedule[vi].loop && states[anchor].prior);
                    if (ifn_batch2_exact_linear(&lw->w_qrgs, s->attn_in_h[0], s->qrgs, s->stream) ||
                        ifn_batch2_exact_linear(&lw->w_k, s->attn_in_h[distinct ? 1 : 0], s->k_proj,
                                                s->stream) ||
                        ifn_batch2_exact_linear(&lw->w_v, s->attn_in_h[distinct ? 2 : 0], s->v_proj,
                                                s->stream))
                        return 1;
                } else
#endif
                    ifn_forward_qkv(s, rows, vi, &states[anchor]);
                if (ifn_batch2_diagnostics && !ifn_batch2_projection_captured && vi == 0) {
                    if (ifn_batch2_projection_diagnose(s, t, vi, &states[anchor]))
                        return 1;
                    ifn_batch2_projection_captured = true;
                }
            } else {
                IFN_BATCH2_PHASE(qkv)
            }
#ifdef IFN_BATCH_SPEC_ROW_ATTN
            for (unsigned j = 0; j < IFN_BATCH_LANES; j++) {
                unsigned i = reverse ? IFN_BATCH_LANES - 1 - j : j;
                if (!t->lane[i].active)
                    continue;
                ifn_batch2_lane_bind(s, t, t->lane[i].history);
                ifn_batch2_row_attention(s, temporal, vi, &states[i],
                                         t->attention_positions + i * 2);
            }
#else
            IFN_BATCH2_PHASE(attention)
#endif
#ifdef IFN_BATCH_SPEC_TRACE
            for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
                if (t->lane[i].active) {
                    ifn_batch2_lane_bind(s, t, t->lane[i].history);
                    ifn_spec_trace_write(s, temporal, vi, "attention_gated_half", s->attn_gated_h,
                                         IFN_INKLING_QUERY, 2, "f16");
                    if (i == 1 && vi == 0 && ifn_spec_trace_data &&
                        ((temporal == 1 && t->lane[i].count == 2) ||
                         (temporal == 2 && t->lane[i].count == 1))) {
                        char name[96];
                        /* First visit is BF16 local KV. Capture its entire ring, in
                         * bounded chunks; compare through the same causal position. */
                        for (unsigned kind = 0; kind < 2; kind++) {
                            const unsigned char *cache = kind ? s->v_cache[0] : s->k_cache[0];
                            for (int32_t part = 0; part < s->kv_cap[0]; part += 256) {
                                size_t count = (size_t)(s->kv_cap[0] - part);
                                if (count > 256)
                                    count = 256;
                                snprintf(name, sizeof name, "kv-%d-%c-%d.bin", temporal,
                                         kind ? 'v' : 'k', part);
                                if (ifn_spec_trace_file(name,
                                                        cache + (size_t)part * IFN_INKLING_KV * 2,
                                                        count * IFN_INKLING_KV * 2))
                                    return 1;
                            }
                        }
                        if (temporal == 2 &&
                            ifn_spec_trace_attention_replay(s, t->lane[i].position))
                            return 1;
                    }
                }
#endif
            if (output) {
                ifn_batch2_group_bind(s, t);
#ifdef IFN_BATCH2_EXACT_DENSE
                if (group_level == IFN_BATCH2_GROUP_EXACT) {
                    if (ifn_batch2_exact_linear(&s->model.layers[s->schedule[vi].layer].w_o,
                                                s->attn_gated_h, s->o_proj, s->stream))
                        return 1;
                } else
#endif
                    ifn_forward_output(s, rows, vi, &states[anchor]);
                if (ifn_batch2_output_diagnostics && !ifn_batch2_projection_captured && vi == 0) {
                    if (ifn_batch2_output_projection_diagnose(s, t, vi, &states[anchor]))
                        return 1;
                    ifn_batch2_projection_captured = true;
                }
            } else {
                IFN_BATCH2_PHASE(output)
            }
            IFN_BATCH2_PHASE(mlp_norm)
            if (controllers) {
                ifn_batch2_group_bind(s, t);
                ifn_forward_mlp_controller(s, rows, vi, &states[anchor]);
            } else {
                IFN_BATCH2_PHASE(mlp_controller)
            }
        } else {
            IFN_BATCH2_PHASE(input)
            IFN_BATCH2_PHASE(qkv)
            IFN_BATCH2_PHASE(attention)
            IFN_BATCH2_PHASE(output)
            IFN_BATCH2_PHASE(mlp_input)
        }
#ifdef IFN_BATCH_MOE
        if (grouped_experts) {
            if (ifn_batch2_grouped_experts(s, t, vi))
                return 1;
        } else
#endif
        {
            IFN_BATCH2_PHASE(experts)
        }
        IFN_BATCH2_PHASE(post)
#undef IFN_BATCH2_PHASE
        if (s->status != IFN_OK)
            return 1;
    }
    for (unsigned j = 0; j < IFN_BATCH_LANES; j++) {
        unsigned i = reverse ? IFN_BATCH_LANES - 1 - j : j;
        if (!t->lane[i].active)
            continue;
        ifn_batch2_lane_bind(s, t, t->lane[i].history);
        ifn_forward_finish(s, temporal, lm, &states[i]);
    }
    return s->status != IFN_OK || ifn_cuda_launch_status();
}

#ifdef IFN_BATCH_GRAPH
typedef struct {
    ifn_session *session;
    ifn_batch2_trial *trial;
    unsigned reverse, level;
    bool lm;
} ifn_cohort_capture;

static int ifn_batch2_capture(void *ctx) {
    ifn_cohort_capture *c = ctx;
    size_t single = c->trial->moe_single_steps, group = c->trial->moe_group_steps;
    int failed = ifn_batch2_phased_forward(c->session, c->trial, c->lm, c->reverse, c->level, true);
    /* Capture enqueues a description, not a forward execution. */
    c->trial->moe_single_steps = single;
    c->trial->moe_group_steps = group;
    return failed;
}

static int ifn_batch2_graph_forward(ifn_session *s, ifn_batch2_trial *t, bool lm, unsigned reverse,
                                    unsigned level) {
    ifn_cohort_graph_key key = {0};
    key.reverse = reverse != 0;
    unsigned active = 0;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        key.rows[i] = t->row_map[i];
        if (!t->lane[i].active)
            continue;
        active++;
        key.mask |= 1u << i;
        ifn_batch2_lane_bind(s, t, t->lane[i].history);
        /* Host token/position storage changes between launches. Keep all H2D
         * outside capture: captured graphs contain device pointers only. */
        if (ifn_cuda_memcpy_h2d_async(s->d_tokens, &t->lane[i].token, 4, s->stream) ||
            ifn_cuda_memcpy_h2d_async(s->d_pos, &t->lane[i].position, 4, s->stream))
            return 1;
    }
    t->graph_inputs_ready = true;
    ifn_cohort_capture capture = {s, t, reverse, level, lm};
    size_t captures = t->graphs.captures;
    uint64_t before = ifn_host_now_ns();
    int failed = ifn_cohort_graph_run(&t->graphs, s->stream, &key, ifn_batch2_capture, &capture);
    if (t->graphs.captures != captures)
        t->graph_prepare_ns += ifn_host_now_ns() - before;
    t->graph_inputs_ready = false;
    t->moe_single_steps += active == 1;
    t->moe_group_steps += active > 1;
    return failed;
}
#endif

static bool ifn_batch2_any_active(const ifn_batch2_trial *t) {
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        if (t->lane[i].active)
            return true;
    return false;
}

static int ifn_batch2_pair(ifn_session *s, ifn_batch2_trial *t, unsigned grouped, unsigned reverse,
                           int cancel_lane, unsigned repetition) {
    int failed = 0;
#ifdef IFN_BATCH_GRAPH
    size_t captures_before = t->graphs.captures, launches_before = t->graphs.launches;
    uint64_t prepare_before = t->graph_prepare_ns;
#endif
#ifdef IFN_BATCH_MOE
    t->moe_single_steps = t->moe_group_steps = 0;
#endif
    bool shared_head = grouped || (ifn_batch2_cohort_layout && !ifn_batch2_teacher_forced);
    bool phased = ifn_batch2_phase_reference && !(ifn_batch2_teacher_forced && !grouped);
    unsigned effective_group_level = grouped ? ifn_batch2_group_level : 0;
#ifdef IFN_BATCH_MOE_BENCH
    shared_head = true;
    phased = true;
    effective_group_level = IFN_BATCH2_GROUP_ALL;
#endif
    size_t disagreements[IFN_BATCH_LANES] = {0};
#ifdef IFN_BATCH_QUEUE
    int32_t predictions[IFN_BATCH_LANES][IFN_BATCH2_OUTPUT] = {{0}};
#endif
    t->mismatch_lane = t->mismatch_index = UINT32_MAX;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
#ifdef IFN_BATCH_QUEUE
        t->row_map[i] = (i + repetition) % IFN_BATCH_LANES;
#else
        t->row_map[i] = reverse ? IFN_BATCH_LANES - 1 - i : i;
#endif
    uint64_t start = ifn_host_now_ns(), handoff = 0;
    ifn_cuda_c_sample_config sample = {0};
    sample.top_p = 1;
    for (unsigned j = 0; j < IFN_BATCH_LANES; j++) {
        unsigned i = reverse ? IFN_BATCH_LANES - 1 - j : j;
        ifn_batch2_lane_bind(s, t, s->arena);
        if (ifn_batch2_generate(s, &t->lane[i], false)) {
            failed = 1;
            goto restore;
        }
        uint64_t before = ifn_host_now_ns();
        if (ifn_cuda_memcpy_d2d_async(t->lane[i].history, s->arena,
                                      ((ifn_batch2_phase_reference && !ifn_batch2_cohort_layout)
                                           ? t->activation.bytes
                                           : t->inventory.bytes),
                                      s->stream) ||
            ifn_cuda_stream_sync(s->stream)) {
            failed = 1;
            goto restore;
        }
        if (ifn_batch2_cohort_layout &&
            (ifn_cuda_memcpy_d2d_async(
                 (unsigned char *)t->cohort_arena + t->cohort.lane[t->row_map[i]].d_sample_cfg,
                 s->d_sample_cfg, sizeof(ifn_cuda_c_sample_config), s->stream) ||
             ifn_cuda_memcpy_d2d_async(
                 (unsigned char *)t->cohort_arena + t->cohort.lane[t->row_map[i]].d_loopcd_cfg,
                 s->d_loopcd_cfg, sizeof(ifn_cuda_c_loop_cd_config), s->stream) ||
             ifn_cuda_stream_sync(s->stream))) {
            failed = 1;
            goto restore;
        }
        handoff += ifn_host_now_ns() - before;
    }
#ifdef IFN_BATCH_QUEUE
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        predictions[i][0] = t->lane[i].output[0];
#endif
    if (ifn_batch2_mma_profile && t->solo_lane >= 0) {
        for (unsigned peer = 0; peer < IFN_BATCH_LANES; peer++) {
            if ((int)peer == t->solo_lane)
                continue;
            t->lane[peer].active = false;
            if (ifn_batch2_cohort_clear(s, &t->cohort, t->cohort_arena, t->row_map[peer])) {
                failed = 1;
                goto restore;
            }
        }
    }
    if (atomic_flag_test_and_set_explicit(&s->busy, memory_order_acquire)) {
        failed = 1;
        goto restore;
    }
    uint64_t decode_start = ifn_host_now_ns();
    if (ifn_cuda_memcpy_h2d(s->d_sample_cfg, &sample, sizeof sample))
        failed = 1;
#ifdef IFN_BATCH2_ROUTE_TRACE
    /* Arming precedes prefill; collecting starts only at the decode boundary. */
    ifn_batch2_route_failed = false;
    ifn_batch2_route_collecting = false;
#endif
    unsigned steps = 0;
    size_t generated = 0;
    while (!failed && ifn_batch2_any_active(t)) {
#ifdef IFN_BATCH2_PROFILE
        /* Skip the shared generation preamble before measuring divergent work. */
        if (ifn_batch2_profile_capture && steps == IFN_BATCH2_PROFILE_SKIP) {
            if (cudaProfilerStart() != cudaSuccess) {
                failed = 1;
                break;
            }
#ifdef IFN_BATCH2_ROUTE_TRACE
            ifn_batch2_route_collecting = true;
#endif
        }
#endif
        if (steps == IFN_BATCH2_CANCEL_AT - 1 && cancel_lane >= 0) {
            if (ifn_batch2_cohort_layout &&
                ifn_batch2_cohort_clear(s, &t->cohort, t->cohort_arena, t->row_map[cancel_lane])) {
                failed = 1;
                break;
            }
            t->lane[cancel_lane].active = false;
        }
        if (!ifn_batch2_any_active(t))
            break;
#ifdef IFN_MOE_OBSERVER
        unsigned active_mask = 0;
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            if (t->lane[i].active)
                active_mask |= 1u << i;
        if (ifn_moe_begin(steps,
                          grouped && !t->capture_profile && t->solo_lane == -1 &&
                              cancel_lane == -1 && repetition == 0,
                          active_mask)) {
            failed = 1;
            break;
        }
#endif
        if (shared_head && ifn_cuda_memset_async(
                               t->norm, 0, IFN_BATCH_LANES * IFN_INKLING_HIDDEN * 4, s->stream)) {
            failed = 1;
            break;
        }
#ifdef IFN_BATCH2_ROUTE_TRACE
        ifn_batch2_route_seen[0] = ifn_batch2_route_seen[1] = 0;
#endif
        bool grouped_experts = false;
#ifdef IFN_BATCH_MOE
        grouped_experts = grouped != 0;
#endif
#ifdef IFN_BATCH_GRAPH
        grouped_experts = true;
        if (phased && grouped) {
            if (ifn_batch2_graph_forward(s, t, !shared_head, reverse, effective_group_level)) {
                failed = 1;
                break;
            }
        } else
#endif
            if (phased && ifn_batch2_phased_forward(s, t, !shared_head, reverse,
                                                    effective_group_level, grouped_experts)) {
            failed = 1;
            break;
        }
        for (unsigned j = 0; j < IFN_BATCH_LANES && !failed; j++) {
            unsigned i = reverse ? IFN_BATCH_LANES - 1 - j : j;
            ifn_batch2_lane *lane = &t->lane[i];
            if (!lane->active)
                continue;
            if (lane->count >= IFN_BATCH2_OUTPUT || lane->position >= IFN_BATCH2_CONTEXT) {
                failed = 1;
                break;
            }
            ifn_batch2_lane_bind(s, t, lane->history);
            s->position = lane->position;
            if (!phased && (ifn_cuda_memcpy_h2d_async(s->d_tokens, &lane->token, 4, s->stream) ||
                            ifn_cuda_memcpy_h2d_async(s->d_pos, &lane->position, 4, s->stream))) {
                failed = 1;
                break;
            }
#ifdef IFN_BATCH2_ROUTE_TRACE
            ifn_batch2_route_lane = i;
#endif
            if (!phased)
                ifn_ar_forward(s, 1, !shared_head);
            if (s->status != IFN_OK || ifn_cuda_launch_status()) {
                failed = 1;
                break;
            }
            if (shared_head) {
                if (ifn_cuda_memcpy_d2d_async(
                        t->norm + (ifn_batch2_mma_profile ? t->row_map[i] : i) * IFN_INKLING_HIDDEN,
                        s->mlp_normed, IFN_INKLING_HIDDEN * 4, s->stream))
                    failed = 1;
            } else if (ifn_cuda_memcpy_d2h_async(&lane->token, s->d_next_tokens, 4, s->stream))
                failed = 1;
            lane->position++;
        }
        int32_t next[IFN_BATCH_LANES];
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            next[i] = -1;
        if (shared_head && !failed) {
            if (ifn_batch2_cohort_layout)
                ifn_batch2_group_bind(s, t);
            /* Greedy only: the stage-2 kernel does not consult d_pos for RNG.
             * Separate rows have private inputs and no KV/ring side effects. */
            ifn_launch_lm_head_argmax(&s->model.unembed, t->norm, s->d_next_tokens, s->lm_logits,
                                      s->lm_blk_val, s->lm_blk_idx, s->d_sample_cfg, s->d_pos, NULL,
                                      NULL, NULL, NULL, NULL, 0, IFN_BATCH_LANES, s->stream);
            if (ifn_cuda_launch_status() ||
                ifn_cuda_memcpy_d2h_async(next, s->d_next_tokens, sizeof next, s->stream))
                failed = 1;
        }
        /* Retire all work before touching async host destinations or rebinding
         * at a public API boundary. No full-history copy in this decode loop. */
        if (ifn_cuda_stream_sync(s->stream))
            failed = 1;
        if (failed)
            break;
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            ifn_batch2_lane *lane = &t->lane[i];
            if (!lane->active)
                continue;
            if (shared_head)
                lane->token = next[ifn_batch2_mma_profile ? t->row_map[i] : i];
            if (lane->token < 0 || lane->token >= IFN_INKLING_VOCAB) {
                failed = 1;
                break;
            }
#ifdef IFN_BATCH_QUEUE
            predictions[i][lane->count] = lane->token;
#endif
            if (ifn_batch2_teacher_forced) {
                if (lane->count >= lane->expected_count) {
                    failed = 1;
                    break;
                }
                disagreements[i] += lane->token != lane->expected[lane->count];
                lane->token = lane->expected[lane->count];
            }
            lane->output[lane->count++] = lane->token;
#if defined(IFN_BATCH2_TASKS) || defined(IFN_BATCH_QUEUE)
            lane->token_times[lane->count - 1] = ifn_host_now_ns();
            lane->time_count = lane->count;
#endif
            generated++;
            if (grouped && ifn_batch2_group_level && !t->capture_profile &&
                (lane->count > lane->expected_count ||
                 lane->token != lane->expected[lane->count - 1])) {
                t->mismatch_lane = i;
                t->mismatch_index = (unsigned)lane->count - 1;
                failed = 1;
                break;
            }
            if (lane->token == 200006 || lane->count == IFN_BATCH2_OUTPUT ||
                (ifn_batch2_teacher_forced && lane->count == lane->expected_count)) {
                if (ifn_batch2_cohort_layout &&
                    ifn_batch2_cohort_clear(s, &t->cohort, t->cohort_arena, t->row_map[i])) {
                    failed = 1;
                    break;
                }
                lane->active = false;
            }
        }
        if (grouped && repetition == 11 && steps == 0 && !failed && !ifn_batch2_mma_profile &&
            !ifn_batch2_teacher_forced)
            failed = ifn_batch2_head_probe(s, t->norm) || ifn_batch2_head_timings(s, t->norm);
#ifdef IFN_BATCH2_ROUTE_TRACE
        if (ifn_batch2_route_collecting && !failed)
            failed = ifn_batch2_route_report(steps - IFN_BATCH2_PROFILE_SKIP);
#endif
#ifdef IFN_MOE_OBSERVER
        if (ifn_moe_end(steps))
            failed = 1;
#endif
        steps++;
#ifdef IFN_BATCH2_PROFILE
        /* Capture eight steady decode iterations, excluding prefill/handoff.
         * Complete the request and compare all outputs even after capture stops. */
        if (ifn_batch2_profile_capture &&
            steps == IFN_BATCH2_PROFILE_SKIP + IFN_BATCH2_PROFILE_STEPS) {
            if (cudaProfilerStop() != cudaSuccess)
                failed = 1;
            ifn_batch2_profile_capture = false;
#ifdef IFN_BATCH2_ROUTE_TRACE
            ifn_batch2_route_collecting = false;
#endif
        }
#endif
    }
#ifdef IFN_BATCH2_PROFILE
    if (ifn_batch2_profile_capture) {
        if (cudaProfilerStop() != cudaSuccess)
            failed = 1;
        ifn_batch2_profile_capture = false;
    }
#endif
#ifdef IFN_BATCH2_ROUTE_TRACE
    ifn_batch2_route_collecting = false;
#endif
    uint64_t end = ifn_host_now_ns();
    if (ifn_batch2_cohort_layout && ifn_batch2_cohort_guards(s, &t->cohort, t->cohort_arena)) {
        fprintf(stderr, "B2 activation guard corruption or guard read failure\n");
        failed = 1;
    }
    atomic_flag_clear_explicit(&s->busy, memory_order_release);
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        ifn_batch2_lane *lane = &t->lane[i];
        if (t->capture_profile ||
            (ifn_batch2_mma_profile && t->solo_lane >= 0 && (int)i != t->solo_lane))
            continue;
        size_t expected = lane->expected_count;
        if ((int)i == cancel_lane && expected > IFN_BATCH2_CANCEL_AT)
            expected = IFN_BATCH2_CANCEL_AT;
        if (lane->count != expected ||
            memcmp(lane->output, lane->expected, lane->count * sizeof(int32_t))) {
            fprintf(stderr, "B2 mismatch grouped=%u reverse=%u cancel=%d lane=%u count=%zu/%zu\n",
                    grouped, reverse, cancel_lane, i, lane->count, expected);
            for (size_t j = 0; j < lane->count && j < expected; j++)
                if (lane->output[j] != lane->expected[j]) {
                    fprintf(stderr, "first differing output %zu: %d != %d\n", j, lane->output[j],
                            lane->expected[j]);
                    break;
                }
            failed = 1;
        }
    }
    printf("{\"kind\":\"pair\",\"execution\":\"%s\",\"variant\":%u,\"group_level\":%u,"
           "\"grouped_head\":%u,\"reverse\":%u,\"cancel_lane\":%d,\"repetition\":%u,\"counts\":[",
           phased ? "phase-reference" : "lane-forward", grouped, effective_group_level,
           (unsigned)shared_head, reverse, cancel_lane, repetition);
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        printf("%s%zu", i ? "," : "", t->lane[i].count);
    printf("],\"decode_tokens\":%zu,\"decode_ns\":%llu,\"wall_ns\":%llu,\"handoff_ns\":%llu,"
           "\"history_bytes_per_lane\":%zu,\"pass\":%s}\n",
           generated, (unsigned long long)(end - decode_start), (unsigned long long)(end - start),
           (unsigned long long)handoff, t->inventory.bytes, failed ? "false" : "true");
#ifdef IFN_BATCH_MOE
    bool expert_enabled = grouped != 0;
#ifdef IFN_BATCH_GRAPH
    expert_enabled = true;
#endif
    printf("{\"kind\":\"moe_dispatch\",\"physical_width\":%u,\"expert_grouped\":%s,"
           "\"row_policy\":\"%s\",\"single_lane_steps\":%zu,\"grouped_steps\":%zu}\n",
           (unsigned)IFN_BATCH_LANES, expert_enabled ? "true" : "false",
           expert_enabled ? "multiple-active" : "per-lane", t->moe_single_steps,
           t->moe_group_steps);
#endif
#ifdef IFN_BATCH_GRAPH
    printf("{\"kind\":\"cohort_graph\",\"enabled\":%s,\"captures\":%zu,"
           "\"launches\":%zu,\"cached\":%zu,\"prepare_ns\":%llu}\n",
           grouped ? "true" : "false", t->graphs.captures - captures_before,
           t->graphs.launches - launches_before, t->graphs.count,
           (unsigned long long)(t->graph_prepare_ns - prepare_before));
#endif
    if (ifn_batch2_teacher_forced) {
        printf("{\"kind\":\"teacher_forced\",\"variant\":%u,\"repetition\":%u,\"reverse\":%u,"
               "\"disagreements\":[",
               grouped, repetition, reverse);
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            printf("%s%zu", i ? "," : "", disagreements[i]);
#ifndef IFN_BATCH_MOE_BENCH
            if (!grouped && disagreements[i])
                failed = 1;
#endif
        }
        printf("],\"start_ns\":%llu,\"end_ns\":%llu}\n", (unsigned long long)decode_start,
               (unsigned long long)end);
#ifdef IFN_BATCH_QUEUE
        printf("{\"kind\":\"queue_predictions\",\"tokens\":[");
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            printf("%s[", i ? "," : "");
            for (size_t j = 0; j < t->lane[i].count; j++)
                printf("%s%d", j ? "," : "", predictions[i][j]);
            printf("]");
        }
        printf("]}\n");
#endif
    }
    if (ifn_batch2_mma_profile) {
        printf("{\"kind\":\"profile_trial\",\"profile\":\"%s\","
               "\"physical_width\":%u,\"group_level\":%u,\"solo_lane\":%d,\"capture\":%s,"
               "\"reverse\":%u,\"cancel_lane\":%d,\"repetition\":%u,\"pass\":%s,\"tokens\":[",
               IFN_BATCH_PROFILE, (unsigned)IFN_BATCH_LANES, ifn_batch2_group_level, t->solo_lane,
               t->capture_profile ? "true" : "false", reverse, cancel_lane, repetition,
               failed ? "false" : "true");
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            printf("%s[", i ? "," : "");
            for (size_t j = 0; j < t->lane[i].count; j++)
                printf("%s%d", j ? "," : "", t->lane[i].output[j]);
            printf("]");
        }
        printf("]}\n");
    }
#if defined(IFN_BATCH2_TASKS) || defined(IFN_BATCH_QUEUE)
    printf("{\"kind\":\"task_timing\",\"solo_lane\":%d,\"repetition\":%u,\"times\":[", t->solo_lane,
           repetition);
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        printf("%s[", i ? "," : "");
        for (size_t j = 0; j < t->lane[i].time_count; j++)
            printf("%s%llu", j ? "," : "", (unsigned long long)t->lane[i].token_times[j]);
        printf("]");
    }
    printf("]}\n");
#endif
    fflush(stdout);
restore:
    /* Original arena remains the owner's allocation even while lane pointers
     * are rebound. Never destroy the session while it addresses a child. */
    ifn_batch2_lane_bind(s, t, s->arena);
    if (ifn_batch2_diagnostics && t->mismatch_index != UINT32_MAX && ifn_batch2_diagnose(s, t))
        fprintf(stderr, "B2 first-divergence diagnostic failed\n");
    return failed;
}

/* Profile-local solo baselines, then occupancy/permutation/masking comparisons.
 * Legacy expectations are retained separately and checked after cohort teardown. */
static int ifn_batch2_mma_qualify(ifn_session *s, ifn_batch2_trial *t, ifn_tokenizer *tokenizer,
                                  unsigned pair) {
    (void)tokenizer;
    (void)pair;
    int32_t legacy[IFN_BATCH_LANES][IFN_BATCH2_OUTPUT];
    size_t counts[IFN_BATCH_LANES];
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        counts[i] = t->lane[i].expected_count;
        memcpy(legacy[i], t->lane[i].expected, counts[i] * sizeof(int32_t));
    }
    t->capture_profile = true;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        t->solo_lane = (int)i;
        if (ifn_batch2_pair(s, t, 1, 0, -1, 0))
            return 1;
        t->lane[i].expected_count = t->lane[i].count;
        memcpy(t->lane[i].expected, t->lane[i].output, t->lane[i].count * sizeof(int32_t));
#ifdef IFN_BATCH2_TASKS
        if (ifn_batch2_task_write("mma", pair, i, tokenizer, t->lane[i].output, t->lane[i].count,
                                  t->lane[i].token_times))
            return 1;
#endif
    }
    t->capture_profile = false;
    t->solo_lane = -1;
    unsigned repeats = 11;
#ifdef IFN_BATCH2_TASKS
    repeats = 3;
#endif
#ifdef IFN_MOE_OBSERVER
    repeats = 1;
#endif
    for (unsigned rep = 0; rep < repeats; rep++)
        if (ifn_batch2_pair(s, t, 1, rep % 2, -1, rep))
            return 1;
#ifndef IFN_MOE_OBSERVER
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        if (ifn_batch2_pair(s, t, 1, i, (int)i, 11))
            return 1;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        t->solo_lane = (int)i;
        if (ifn_batch2_pair(s, t, 1, 1, -1, 12))
            return 1;
    }
    t->solo_lane = -1;
#endif
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        int32_t output[IFN_BATCH2_OUTPUT];
        ifn_generate_stats stats = {0};
        if (ifn_session_generate(s, t->lane[i].prompt, t->lane[i].tokens, IFN_BATCH2_OUTPUT, output,
                                 IFN_BATCH2_OUTPUT, NULL, NULL, &stats) ||
            stats.generated_tokens != counts[i] ||
            memcmp(output, legacy[i], counts[i] * sizeof(int32_t)))
            return 1;
    }
    return 0;
}

#ifdef IFN_BATCH_SPEC
#include "batch_spec.h"
#endif

int main(int argc, char **argv) {
#ifdef IFN_BATCH_SPEC
    if (argc != 3)
        return 2;
#ifdef IFN_BATCH_MTP
    ifn_spec_timing = !strcmp(argv[2], "--spec-timing");
#endif
    if (strcmp(argv[2], "--spec-frontier") && !ifn_spec_timing)
        return 2;
#endif
#ifdef IFN_BATCH_GRAPH
    /* Graph keys assume one fixed grouped profile and greedy sampling. Reject
     * other diagnostic modes before loading a model or acquiring the GPU. */
    if (argc != 3 || (strcmp(argv[2], "--mma-profile") && strcmp(argv[2], "--mma-throughput")))
        return 2;
#endif
    if (argc == 3) {
        ifn_batch2_output_diagnostics = !strcmp(argv[2], "--diagnose-output");
        ifn_batch2_diagnostics =
            ifn_batch2_output_diagnostics || !strcmp(argv[2], "--diagnose-qkv");
        ifn_batch2_cohort_layout = ifn_batch2_diagnostics || !strcmp(argv[2], "--cohort-reference");
        const char *names[] = {"--grouped-qkv",    "--grouped-dense",
                               "--grouped-all",    "--grouped-controllers",
                               "--grouped-output", "--grouped-output-controllers"};
        for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++)
            if (!strcmp(argv[2], names[i])) {
                ifn_batch2_cohort_layout = true;
                ifn_batch2_group_level = i + 1;
            }
        if (ifn_batch2_diagnostics)
            ifn_batch2_group_level =
                ifn_batch2_output_diagnostics ? IFN_BATCH2_GROUP_OUTPUT : IFN_BATCH2_GROUP_QKV;
#ifdef IFN_BATCH2_EXACT_DENSE
        if (!strcmp(argv[2], "--grouped-exact")) {
            ifn_batch2_cohort_layout = true;
            ifn_batch2_group_level = IFN_BATCH2_GROUP_EXACT;
        }
#endif
        ifn_batch2_mma_profile = !strcmp(argv[2], "--mma-profile");
        ifn_batch2_teacher_forced = !strcmp(argv[2], "--mma-throughput");
        if (ifn_batch2_mma_profile || ifn_batch2_teacher_forced) {
            ifn_batch2_cohort_layout = true;
            ifn_batch2_group_level = IFN_BATCH2_GROUP_ALL;
        }
        ifn_batch2_phase_reference =
            !strcmp(argv[2], "--phase-reference") || ifn_batch2_cohort_layout;
    }
#ifdef IFN_BATCH_SPEC
    ifn_batch2_mma_profile = ifn_batch2_cohort_layout = ifn_batch2_phase_reference = true;
    ifn_batch2_group_level = IFN_BATCH2_GROUP_ALL;
#endif
#ifdef IFN_BATCH2_PROFILE
    int profile = argc == 3 &&
                  (!strcmp(argv[2], "--profile-serial") || !strcmp(argv[2], "--profile-grouped"));
    unsigned profile_grouped = profile && !strcmp(argv[2], "--profile-grouped");
    if ((argc != 2 && !profile && !ifn_batch2_phase_reference) || strlen(argv[1]) > 1500)
#else
    if ((argc != 2 && !ifn_batch2_phase_reference) || strlen(argv[1]) > 1500)
#endif
        return 2;
#if IFN_BATCH_LANES != 2
    if (!ifn_batch2_mma_profile && !ifn_batch2_teacher_forced)
        return 2;
#endif
    int failed = 0;
    ifn_batch2_trial *trial = calloc(1, sizeof *trial);
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *s = NULL;
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    ifn_device_scope scope = {-1, NULL};
    char path[1800], text[100000], rendered[110000];
#define IFN_BATCH2_TRY(call)                                                                       \
    do {                                                                                           \
        if ((call)) {                                                                              \
            fprintf(stderr, "B2 failure at line %d: %s\n", __LINE__, ifn_last_error());            \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_BATCH2_TRY(!trial);
    trial->solo_lane = -1;
    snprintf(path, sizeof path, "%s/tokenizer.json", argv[1]);
    IFN_BATCH2_TRY(ifn_tokenizer_open(path, NULL, &tokenizer));
    IFN_BATCH2_TRY(ifn_tokenizer_scratch_create(NULL, &scratch));
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
#ifdef IFN_BATCH_MTP
    char mtp_path[1800];
    snprintf(mtp_path, sizeof mtp_path, "%s/mtp.safetensors", argv[1]);
    IFN_BATCH2_TRY(ifn_inkling_checkpoint_open(path, mtp_path, NULL, &checkpoint));
#else
    IFN_BATCH2_TRY(ifn_inkling_checkpoint_open(path, NULL, NULL, &checkpoint));
#endif
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    wc.mode = 2;
#ifdef IFN_BATCH_MTP
    wc.with_mtp = 1;
#else
    wc.with_mtp = 0;
#endif
    IFN_BATCH2_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_BATCH2_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = IFN_BATCH2_CONTEXT;
    sc.use_graphs = 0;
    IFN_BATCH2_TRY(ifn_session_create(weights, &sc, NULL, &s));
#ifdef IFN_BATCH_MTP
    IFN_BATCH2_TRY(!ifn_batch_mtp_inventory_init(s, &trial->inventory, &trial->mtp,
                                                 ifn_sizeof_expert_groups()));
#else
    IFN_BATCH2_TRY(!ifn_batch2_inventory_init(s, &trial->inventory));
#endif
    IFN_BATCH2_TRY(
        weights->backend.enter(weights->backend.context, weights->config.device, &scope));
    size_t available = 0, extra = 0;
    IFN_BATCH2_TRY(!ifn_batch2_activation_init(s, &trial->activation, ifn_sizeof_expert_groups()));
    size_t lane_bytes = (ifn_batch2_phase_reference && !ifn_batch2_cohort_layout)
                            ? trial->activation.bytes
                            : trial->inventory.bytes;
#ifdef IFN_BATCH_SPEC
    IFN_BATCH2_TRY(!ifn_batch2_cohort_plan_rows(&trial->cohort, ifn_sizeof_expert_groups(), 2));
#else
    IFN_BATCH2_TRY(!ifn_batch2_cohort_plan(&trial->cohort, ifn_sizeof_expert_groups()));
#endif
    IFN_BATCH2_TRY(!ifn_size_mul(lane_bytes, IFN_BATCH_LANES, &extra));
    if (ifn_batch2_cohort_layout)
        IFN_BATCH2_TRY(!ifn_size_add(extra, trial->cohort.bytes, &extra));
#ifdef IFN_BATCH_SPEC_ROW_ATTN
    IFN_BATCH2_TRY(!ifn_size_add(extra, sizeof trial->host_attention_positions, &extra));
#endif
    IFN_BATCH2_TRY(weights->backend.available(weights->backend.context, &available));
    /* Explicit experiment cap: 64 GiB owned arenas, >=8 GiB free headroom.
     * Allocation/preparation failure is a failed trial, never a partial cohort. */
    IFN_BATCH2_TRY(extra > available || available - extra < (size_t)8 * 1024 * 1024 * 1024);
    IFN_BATCH2_TRY((uint64_t)weights->capacity + s->capacity + extra >
                   UINT64_C(64) * 1024 * 1024 * 1024);
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        IFN_BATCH2_TRY(ifn_cuda_malloc(&trial->lane[i].history, lane_bytes));
#ifdef IFN_BATCH_SPEC_ROW_ATTN
    IFN_BATCH2_TRY(ifn_cuda_malloc((void **)&trial->attention_positions,
                                   sizeof trial->host_attention_positions));
#endif
    size_t norm_rows = IFN_BATCH_LANES;
#ifdef IFN_BATCH_SPEC
    norm_rows *= 2;
#endif
    IFN_BATCH2_TRY(ifn_cuda_malloc((void **)&trial->norm, norm_rows * IFN_INKLING_HIDDEN * 4));
    if (ifn_batch2_cohort_layout) {
        IFN_BATCH2_TRY(ifn_cuda_malloc(&trial->cohort_arena, trial->cohort.bytes));
        IFN_BATCH2_TRY(
            ifn_cuda_memset_async(trial->cohort_arena, 0xa5, trial->cohort.bytes, s->stream));
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            IFN_BATCH2_TRY(ifn_batch2_cohort_clear(s, &trial->cohort, trial->cohort_arena, i));
        IFN_BATCH2_TRY(ifn_cuda_stream_sync(s->stream));
    }
#ifdef IFN_BATCH_LONG
    IFN_BATCH2_TRY(!ifn_batch2_mma_profile);
    unsigned pairs[4 / IFN_BATCH_LANES][IFN_BATCH_LANES];
    for (unsigned i = 0; i < 4; i++)
        pairs[i / IFN_BATCH_LANES][i % IFN_BATCH_LANES] = i;
#elif defined(IFN_BATCH_QUEUE)
    const unsigned queue[] = {0, 1, 2, 3, 4, 5, 6, 0};
    unsigned pairs[8 / IFN_BATCH_LANES][IFN_BATCH_LANES];
    for (unsigned i = 0; i < 8; i++)
        pairs[i / IFN_BATCH_LANES][i % IFN_BATCH_LANES] = queue[i];
#elif defined(IFN_BATCH2_TASKS)
    IFN_BATCH2_TRY(!ifn_batch2_mma_profile);
    const unsigned pairs[][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 0}};
#else
    const unsigned pairs[][2] = {{0, 2}, {3, 5}, {4, 6}};
#endif
    for (unsigned pair = 0; pair < sizeof pairs / sizeof pairs[0]; pair++) {
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
            size_t bytes = 0;
#ifdef IFN_BATCH2_TASKS
            IFN_BATCH2_TRY(ifn_batch2_task_prompt(pairs[pair][i], text, sizeof text));
#else
            IFN_BATCH2_TRY(ifn_benchmark_prompt(pairs[pair][i], text, sizeof text));
#endif
            IFN_BATCH2_TRY(ifn_render_user_prompt(text, strlen(text), IFN_THINK_NONE, rendered,
                                                  sizeof rendered, &bytes));
            IFN_BATCH2_TRY(ifn_tokenizer_encode(tokenizer, rendered, bytes, 1, scratch,
                                                trial->lane[i].prompt, IFN_BATCH2_CONTEXT,
                                                &trial->lane[i].tokens));
            IFN_BATCH2_TRY(ifn_batch2_generate(s, &trial->lane[i], true));
#ifdef IFN_BATCH2_TASKS
            IFN_BATCH2_TRY(
                ifn_batch2_task_write("legacy", pair, i, tokenizer, trial->lane[i].expected,
                                      trial->lane[i].expected_count, trial->lane[i].token_times));
#endif
        }
        printf("{\"kind\":\"workload\",\"pair\":%u,\"physical_width\":%u,\"cases\":[", pair,
               (unsigned)IFN_BATCH_LANES);
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            printf("%s%u", i ? "," : "", pairs[pair][i]);
        printf("],\"prompt_tokens\":[");
        for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
            printf("%s%zu", i ? "," : "", trial->lane[i].tokens);
        printf("]}\n");
#ifdef IFN_BATCH2_PROFILE
        if (profile) {
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, profile_grouped, 0, -1, 0));
            ifn_batch2_profile_capture = true;
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, profile_grouped, 0, -1, 1));
            continue;
        }
#endif
        if (ifn_batch2_teacher_forced) {
            printf("{\"kind\":\"forced_tokens\",\"tokens\":[");
            for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
                printf("%s[", i ? "," : "");
                for (size_t j = 0; j < trial->lane[i].expected_count; j++)
                    printf("%s%d", j ? "," : "", trial->lane[i].expected[j]);
                printf("]");
            }
            printf("]}\n");
        }
#ifdef IFN_BATCH_SPEC
        if (ifn_batch2_mma_profile) {
            int spec_status = ifn_spec_pair(s, trial, pair);
            if (spec_status < 0) {
                fprintf(stderr, "speculative retirement failed; retaining GPU owner\n");
                return 1;
            }
            IFN_BATCH2_TRY(spec_status);
            continue;
        }
#endif
        if (ifn_batch2_mma_profile) {
            IFN_BATCH2_TRY(ifn_batch2_mma_qualify(s, trial, tokenizer, pair));
            continue;
        }
        /* One unmeasured warmup block followed by ten C -> candidate -> C blocks. */
        for (unsigned rep = 0; rep < 11; rep++) {
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, 0, rep % 2, -1, rep));
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, 1, rep % 2, -1, rep));
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, 0, rep % 2, -1, rep));
        }
        if (!ifn_batch2_teacher_forced) {
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, 1, 0, 0, 11));
            IFN_BATCH2_TRY(ifn_batch2_pair(s, trial, 1, 1, 1, 11));
        }
        /* Probe the released singleton again after pointer restoration. */
        int32_t probe[IFN_BATCH2_OUTPUT];
        ifn_generate_stats stats;
        IFN_BATCH2_TRY(ifn_session_generate(s, trial->lane[0].prompt, trial->lane[0].tokens,
                                            IFN_BATCH2_OUTPUT, probe, IFN_BATCH2_OUTPUT, NULL, NULL,
                                            &stats));
        IFN_BATCH2_TRY(stats.generated_tokens != trial->lane[0].expected_count ||
                       memcmp(probe, trial->lane[0].expected, stats.generated_tokens * 4));
    }
done:
    if (s && scope.device >= 0) {
        /* A failed sync/free retains the process-owned allocation until exit;
         * never retry inference after a CUDA error. This executable owns no service. */
        if (ifn_cuda_stream_sync(s->stream))
            failed = 1;
#ifdef IFN_BATCH_GRAPH
        if (trial && ifn_cohort_graph_close(&trial->graphs, s->stream)) {
            /* Poisoned native process: retain arenas rather than free memory
             * still referenced by an unretired graph. Process exit reclaims it. */
            fprintf(stderr, "cohort graph retirement failed; retaining GPU owner\n");
            return 1;
        }
#endif
        if (trial) {
            for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
                if (trial->lane[i].history && ifn_cuda_free(trial->lane[i].history))
                    failed = 1;
            if (trial->cohort_arena && ifn_cuda_free(trial->cohort_arena))
                failed = 1;
#ifdef IFN_BATCH_SPEC_ROW_ATTN
            if (trial->attention_positions && ifn_cuda_free(trial->attention_positions))
                failed = 1;
#endif
            if (trial->norm && ifn_cuda_free(trial->norm))
                failed = 1;
        }
        if (weights->backend.leave(weights->backend.context, &scope))
            failed = 1;
    }
    if (s && ifn_session_destroy(&s))
        failed = 1;
    if (weights && ifn_gpu_weights_destroy(&weights))
        failed = 1;
    if (checkpoint)
        ifn_inkling_checkpoint_close(checkpoint);
    if (scratch)
        ifn_tokenizer_scratch_destroy(scratch);
    if (tokenizer)
        ifn_tokenizer_close(tokenizer);
    free(trial);
    return failed;
}

#if IFN_BATCH_LANES != 2 && !defined(IFN_BATCH_QUEUE) && !defined(IFN_BATCH_LONG)
#error "Wider native qualification requires an explicit fixed-queue target"
#endif
#if IFN_BATCH_LANES != 2 && defined(IFN_BATCH2_TASKS) && !defined(IFN_BATCH_LONG)
#error "Long-budget task qualification is currently B2 only"
#endif

#if defined(IFN_BATCH_LONG) &&                                                                     \
    (!defined(IFN_BATCH2_TASKS) || (IFN_BATCH_LANES != 2 && IFN_BATCH_LANES != 4))
#error "Long-output qualification requires task I/O and width two or four"
#endif
