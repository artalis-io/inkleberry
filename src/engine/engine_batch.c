/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_batch_internal.h"
#include <string.h>

static ifn_status ifn_batch_error(ifn_status status, const char *text) {
    return ifn_error(status, text);
}

static void ifn_batch_restore(ifn_batch_executor *e) {
    ifn_session *s = e->session;
    ifn_batch2_bind(s, &e->inventory, s->arena);
    if (e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1)
        ifn_batch_mtp_bind(s, &e->mtp, s->arena);
    ifn_batch2_activation_bind(s, &e->original, s->arena);
}

static ifn_status ifn_batch_gpu(ifn_batch_executor *e, int code) {
    if (!code)
        return IFN_OK;
    e->poisoned = true;
    e->session->poisoned = true;
    return ifn_batch_error(code == 2 ? IFN_OUT_OF_MEMORY : IFN_GPU_ERROR,
                           "batch device operation failed; close executor");
}

static bool ifn_batch_lock(ifn_batch_executor *e) {
    return e && !atomic_flag_test_and_set_explicit(&e->busy, memory_order_acquire);
}

static ifn_status ifn_batch_unlock(ifn_batch_executor *e, ifn_status status) {
    atomic_flag_clear_explicit(&e->busy, memory_order_release);
    return status;
}

static int ifn_batch_leave(ifn_batch_executor *e, const ifn_device_scope *scope) {
    if (scope->device < 0)
        return 0;
    const ifn_weight_backend *b = &e->session->weights->backend;
    int code = b->leave(b->context, scope);
    if (code) {
        e->restore_scope = *scope;
        e->restore_pending = true;
    }
    return code;
}

static ifn_status ifn_batch_layout(ifn_session *s, ifn_batch_executor *e) {
    size_t groups = ifn_sizeof_expert_groups(), histories, extra, combined;
    bool mtp = e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1;
    unsigned temporal = mtp ? 2 : 1;
    if (!s->ready || s->poisoned || (mtp && !s->model.dspark.loaded) ||
        !(mtp ? ifn_batch_mtp_inventory_init(s, &e->inventory, &e->mtp, groups)
              : ifn_batch2_inventory_init(s, &e->inventory)) ||
        !ifn_batch2_activation_init(s, &e->original, groups) ||
        !ifn_batch2_cohort_plan_rows(&e->cohort, groups, temporal))
        return IFN_UNSUPPORTED;
    else if (!ifn_size_mul(e->inventory.bytes, IFN_BATCH_WIDTH, &histories) ||
             !ifn_size_add(histories, e->cohort.bytes, &extra) ||
             !ifn_size_add(extra, temporal * IFN_BATCH_WIDTH * IFN_INKLING_HIDDEN * 4, &extra) ||
             (mtp && !ifn_size_add(extra, sizeof e->attention_positions, &extra)) ||
             !ifn_size_add(s->weights->capacity, s->capacity, &combined) ||
             !ifn_size_add(combined, extra, &combined))
        return IFN_LIMIT;
    else {
        e->plan =
            (ifn_batch_plan){sizeof *e,       histories,
                             e->cohort.bytes, temporal * IFN_BATCH_WIDTH * IFN_INKLING_HIDDEN * 4,
                             extra,           combined,
                             s->capacity};
    }
    return IFN_OK;
}

ifn_status ifn_batch_executor_describe_profile(ifn_session *s, uint32_t profile,
                                               ifn_batch_plan *out) {
    if (out)
        memset(out, 0, sizeof *out);
    if (!s || !out)
        return IFN_INVALID_ARGUMENT;
    if (atomic_flag_test_and_set_explicit(&s->busy, memory_order_acquire))
        return IFN_BUSY;
    if (profile != IFN_BATCH_PROFILE_MMA_V1 && profile != IFN_BATCH_PROFILE_MMA_MTP1_V1) {
        atomic_flag_clear_explicit(&s->busy, memory_order_release);
        return IFN_UNSUPPORTED;
    }
    ifn_batch_executor e = {0};
    e.config.profile = profile;
    ifn_status rc = ifn_batch_layout(s, &e);
    if (!rc)
        *out = e.plan;
    atomic_flag_clear_explicit(&s->busy, memory_order_release);
    return rc;
}

ifn_status ifn_batch_executor_describe(ifn_session *s, ifn_batch_plan *out) {
    return ifn_batch_executor_describe_profile(s, IFN_BATCH_PROFILE_MMA_V1, out);
}

ifn_status ifn_batch_executor_create(ifn_session *s, const ifn_batch_config *config,
                                     ifn_batch_executor **out) {
    if (out)
        *out = NULL;
    if (!s || !config || !out || !config->additional_device_limit)
        return ifn_batch_error(IFN_INVALID_ARGUMENT, "invalid batch configuration");
    if (config->profile != IFN_BATCH_PROFILE_MMA_V1 &&
        config->profile != IFN_BATCH_PROFILE_MMA_MTP1_V1)
        return ifn_batch_error(IFN_UNSUPPORTED, "explicit grouped MMA profile required");
    if (atomic_flag_test_and_set_explicit(&s->busy, memory_order_acquire))
        return ifn_batch_error(IFN_BUSY, "parent session operation active");
    ifn_batch_executor *e = s->allocator.allocate(s->allocator.context, sizeof *e);
    ifn_status rc = IFN_OK;
    if (!e)
        rc = IFN_OUT_OF_MEMORY;
    else {
        memset(e, 0, sizeof *e);
        atomic_flag_clear(&e->busy);
        e->session = s;
        e->config = *config;
        e->sample.top_p = 1;
        rc = ifn_batch_layout(s, e);
        if (!rc && e->plan.additional_device_bytes > config->additional_device_limit)
            rc = IFN_LIMIT;
    }
    if (rc != IFN_OK) {
        if (e)
            s->allocator.release(s->allocator.context, e);
        atomic_flag_clear_explicit(&s->busy, memory_order_release);
        return ifn_batch_error(rc, "batch planning failed; parent remains unchanged");
    }
    *out = e;
    return IFN_OK;
}

ifn_status ifn_batch_executor_plan(const ifn_batch_executor *e, ifn_batch_plan *out) {
    if (out)
        memset(out, 0, sizeof *out);
    if (!e || !out)
        return ifn_batch_error(IFN_INVALID_ARGUMENT, "missing batch plan arguments");
    *out = e->plan;
    return IFN_OK;
}

ifn_status ifn_batch_executor_prepare(ifn_batch_executor *e) {
    if (!e)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    if (e->prepared || e->poisoned)
        return ifn_batch_unlock(e, IFN_BUSY);
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    ifn_device_scope scope = {-1, NULL};
    size_t available = 0;
    int code = b->enter(b->context, s->weights->config.device, &scope);
    if (!code)
        code = b->available(b->context, &available);
    if (!code && (available < e->plan.additional_device_bytes ||
                  available - e->plan.additional_device_bytes < e->config.free_headroom)) {
        int leave = ifn_batch_leave(e, &scope);
        if (leave)
            return ifn_batch_unlock(e, ifn_batch_gpu(e, leave));
        return ifn_batch_unlock(e, IFN_OUT_OF_MEMORY);
    }
    for (unsigned i = 0; i < IFN_BATCH_WIDTH && !code; i++)
        code = b->allocate(b->context, &e->lane[i].history, e->inventory.bytes);
    if (!code)
        code = b->allocate(b->context, &e->arena, e->cohort.bytes);
    if (!code)
        code = b->allocate(b->context, (void **)&e->norm, e->plan.head_bytes);
    if (!code && e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1)
        code = b->allocate(b->context, &e->device_positions, sizeof e->attention_positions);
    if (!code)
        code = ifn_cuda_memset_async(e->arena, 0, e->cohort.bytes, s->stream);
    if (!code)
        code = b->sync(b->context, s->stream);
    if (scope.device >= 0) {
        int leave = ifn_batch_leave(e, &scope);
        if (!code)
            code = leave;
    }
    e->prepared = code == 0;
    return ifn_batch_unlock(e, ifn_batch_gpu(e, code));
}

static bool ifn_batch_cancelled(const ifn_batch_lane *lane) {
    const ifn_run_control *c = lane->input.control;
    return c && c->cancelled(c->context);
}

static void ifn_batch_stop(ifn_batch_lane *lane, uint32_t reason, ifn_status status) {
    lane->active = false;
    lane->result.generation.finish_reason = reason;
    lane->result.status = status;
}

static void ifn_batch_emit(ifn_batch_executor *e, ifn_batch_lane *lane) {
    ifn_generate_stats *r = &lane->result.generation;
    if (ifn_batch_cancelled(lane) ||
        atomic_load_explicit(&e->session->cancelled, memory_order_acquire)) {
        ifn_batch_stop(lane, IFN_FINISH_CANCELLED, IFN_CANCELLED);
        return;
    }
    r->generated_tokens++;
    r->last_token = lane->token;
    if (lane->input.emit && !lane->input.emit(lane->input.context, lane->token))
        ifn_batch_stop(lane, IFN_FINISH_CALLBACK, IFN_OK);
    else if (lane->token == 200006)
        ifn_batch_stop(lane, IFN_FINISH_EOS, IFN_OK);
    else if (r->generated_tokens == lane->input.max_new)
        ifn_batch_stop(lane, IFN_FINISH_LENGTH, IFN_OK);
}

static int ifn_batch_prefill(ifn_batch_executor *e, const ifn_batch_input *input, size_t count,
                             ifn_status *status) {
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    int code = 0;
    ifn_status rc = IFN_OK;
    for (size_t i = 0; i < count && !code; i++) {
        ifn_batch_lane *lane = &e->lane[input[i].slot];
        if (ifn_batch_cancelled(lane)) {
            ifn_batch_stop(lane, IFN_FINISH_CANCELLED, IFN_CANCELLED);
            continue;
        }
        ifn_batch_restore(e);
        if (e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1) {
            ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
            options.draft_tokens = 1;
            rc = ifn_session_generate_owned_options(s, lane->input.tokens, lane->input.token_count,
                                                    &options, &lane->token, lane->input.control);
        } else
            rc = ifn_session_generate_owned(s, lane->input.tokens, lane->input.token_count,
                                            &lane->token, lane->input.control);
        if (rc == IFN_CANCELLED) {
            ifn_batch_stop(lane, IFN_FINISH_CANCELLED, rc);
            s->status = IFN_OK;
            rc = IFN_OK;
            continue;
        }
        if (rc != IFN_OK)
            break;
        lane->position = s->position;
        code = b->copy(b->context, lane->history, s->arena, e->inventory.bytes, 2, s->stream);
        if (!code)
            code = b->copy(b->context,
                           (unsigned char *)e->arena + e->cohort.lane[input[i].slot].d_loopcd_cfg,
                           s->d_loopcd_cfg, sizeof(ifn_cuda_c_loop_cd_config), 2, s->stream);
        if (!code)
            code = b->sync(b->context, s->stream);
        if (code)
            break;
        lane->active = true;
        ifn_batch_emit(e, lane);
    }
    *status = rc;
    return code;
}

static bool ifn_batch_active(const ifn_batch_executor *e) {
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++)
        if (e->lane[i].active)
            return true;
    return false;
}

static int ifn_batch_advance(ifn_batch_executor *e, ifn_status *status) {
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    int code = 0;
    ifn_status rc = IFN_OK;
    unsigned active = 0;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        ifn_batch_lane *lane = &e->lane[i];
        if (lane->active && (ifn_batch_cancelled(lane) ||
                             atomic_load_explicit(&s->cancelled, memory_order_acquire))) {
            ifn_batch_stop(lane, IFN_FINISH_CANCELLED, IFN_CANCELLED);
            code = ifn_batch2_cohort_clear(s, &e->cohort, e->arena, i);
            if (code)
                break;
        }
        active += lane->active;
    }
    if (code || !active)
        return code;
    bool mtp = e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1;
    if (mtp)
        code = ifn_batch_spec_propose(e);
    if (!code)
        code = ifn_batch_forward(e);
    if (!code && mtp)
        code = ifn_batch_spec_verify(e);
    if (!code)
        code = b->sync(b->context, s->stream);
    if (s->status != IFN_OK)
        rc = s->status;
    if (code || rc != IFN_OK) {
        *status = rc;
        return code;
    }
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        ifn_batch_lane *lane = &e->lane[i];
        if (!lane->active)
            continue;
        if (mtp) {
            const ifn_batch_spec_result *r = &e->spec_result[i];
            unsigned expected = e->next[2 * i] == lane->verify_tokens[1] ? 2 : 1;
            if (r->count != (int32_t)expected || r->position != lane->position + r->count ||
                r->anchor != e->next[2 * i + expected - 1] ||
                memcmp(r->accepted, e->next + 2 * i, expected * sizeof(int32_t))) {
                code = -1;
                break;
            }
            for (unsigned row = 0; row < expected && lane->active; row++) {
                if (r->accepted[row] < 0 || r->accepted[row] >= IFN_INKLING_VOCAB) {
                    code = -1;
                    break;
                }
                lane->token = r->accepted[row];
                lane->position++;
                ifn_batch_emit(e, lane);
            }
        } else {
            if (e->next[i] < 0 || e->next[i] >= IFN_INKLING_VOCAB) {
                code = -1;
                break;
            }
            lane->token = e->next[i];
            lane->position++;
            ifn_batch_emit(e, lane);
        }
        if (!lane->active)
            code = ifn_batch2_cohort_clear(s, &e->cohort, e->arena, i);
        if (code)
            break;
    }
    *status = rc;
    return code;
}

/* End a bounded operation before making any newly terminal lane observable.
 * A failed synchronization/restore cannot authorize release or another step. */
static ifn_status ifn_batch_boundary(ifn_batch_executor *e, ifn_device_scope *scope, bool entered,
                                     int code, ifn_status rc) {
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    int sync = entered ? b->sync(b->context, s->stream) : 0;
    if (!code)
        code = sync;
    if (scope->device >= 0) {
        int leave = ifn_batch_leave(e, scope);
        if (!code)
            code = leave;
    }
    if (!sync)
        ifn_batch_restore(e);
    s->request_control = NULL;
    ifn_prefix_invalidate(s);
    if (code)
        rc = ifn_batch_gpu(e, code);
    if (rc) {
        e->poisoned = s->poisoned = true;
        return rc;
    }
    e->quiescent = true;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++)
        if (e->lane[i].occupied && !e->lane[i].active && !e->lane[i].prefilling)
            e->lane[i].terminal = true;
    return IFN_OK;
}

static ifn_status ifn_batch_inputs(const ifn_batch_executor *e, const ifn_batch_input *input,
                                   size_t count) {
    unsigned mask = 0;
    const ifn_session *s = e->session;
    for (size_t i = 0; i < count; i++) {
        const ifn_batch_input *in = &input[i];
        if (in->profile != e->config.profile)
            return IFN_UNSUPPORTED;
        if (in->slot >= IFN_BATCH_WIDTH || (mask & (1u << in->slot)) || !in->tokens ||
            !in->token_count || !in->max_new || in->token_count > s->config.context_tokens ||
            in->max_new > s->config.context_tokens - in->token_count ||
            (in->control && !in->control->cancelled))
            return IFN_INVALID_ARGUMENT;
        for (size_t j = 0; j < in->token_count; j++)
            if (in->tokens[j] < 0 || in->tokens[j] >= IFN_INKLING_VOCAB)
                return IFN_INVALID_ARGUMENT;
        mask |= 1u << in->slot;
    }
    return IFN_OK;
}

static ifn_status ifn_batch_begin_impl(ifn_batch_executor *e, const ifn_batch_input *input,
                                       size_t count, ifn_batch_ticket *tickets, bool deferred) {
    if (!e || !input || !tickets || !count || count > IFN_BATCH_WIDTH)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    if (!e->prepared || e->used || e->poisoned)
        return ifn_batch_unlock(e, IFN_BUSY);
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++)
        if (e->lane[i].occupied)
            return ifn_batch_unlock(e, IFN_BUSY);
    if (deferred && (e->session->prefix.enabled || e->session->model.dspark.loaded))
        return ifn_batch_unlock(e, IFN_UNSUPPORTED);
    ifn_status rc = ifn_batch_inputs(e, input, count);
    if (rc)
        return ifn_batch_unlock(e, rc);
    for (size_t i = 0; i < count; i++)
        if (e->lane[input[i].slot].generation == UINT64_MAX)
            return ifn_batch_unlock(e, IFN_LIMIT);
    e->incremental = true;
    e->quiescent = false;
    ifn_session *s = e->session;
    atomic_store_explicit(&s->cancelled, false, memory_order_release);
    ifn_prefix_invalidate(s);
    s->prefix_info = (ifn_prefix_info)IFN_PREFIX_INFO_INIT;
    for (size_t i = 0; i < count; i++) {
        ifn_batch_lane *lane = &e->lane[input[i].slot];
        lane->generation++;
        lane->occupied = true;
        lane->terminal = lane->active = false;
        lane->prefilling = deferred;
        lane->prefill = (ifn_prefill_cursor){0};
        lane->input = input[i];
        memset(&lane->result, 0, sizeof lane->result);
        lane->result.profile = e->config.profile;
        lane->result.generation.prompt_tokens = (uint32_t)input[i].token_count;
        lane->result.generation.last_token = -1;
        tickets[i] = (ifn_batch_ticket){lane->generation, input[i].slot};
    }
    if (deferred) {
        e->quiescent = true;
        return ifn_batch_unlock(e, IFN_OK);
    }
    const ifn_weight_backend *b = &s->weights->backend;
    ifn_device_scope scope = {-1, NULL};
    int code = b->enter(b->context, s->weights->config.device, &scope);
    bool entered = code == 0;
    if (!code)
        code = ifn_cuda_memset_async(e->arena, 0, e->cohort.bytes, s->stream);
    if (!code)
        code = ifn_batch_prefill(e, input, count, &rc);
    for (unsigned i = 0; i < IFN_BATCH_WIDTH && !code && !rc; i++)
        if (!e->lane[i].active)
            code = ifn_batch2_cohort_clear(s, &e->cohort, e->arena, i);
    rc = ifn_batch_boundary(e, &scope, entered, code, rc);
    return ifn_batch_unlock(e, rc);
}

ifn_status ifn_batch_executor_begin(ifn_batch_executor *e, const ifn_batch_input *input,
                                    size_t count, ifn_batch_ticket *tickets) {
    return ifn_batch_begin_impl(e, input, count, tickets, false);
}

ifn_status ifn_batch_executor_begin_deferred(ifn_batch_executor *e, const ifn_batch_input *input,
                                             size_t count, ifn_batch_ticket *tickets) {
    return ifn_batch_begin_impl(e, input, count, tickets, true);
}

ifn_status ifn_batch_executor_admit(ifn_batch_executor *e, const ifn_batch_input *input,
                                    ifn_batch_ticket *ticket) {
    if (!e || !input || !ticket)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    if (!e->prepared || !e->incremental || e->used || e->poisoned || !e->quiescent)
        return ifn_batch_unlock(e, IFN_BUSY);
    ifn_status rc = ifn_batch_inputs(e, input, 1);
    if (rc)
        return ifn_batch_unlock(e, rc);
    ifn_batch_lane *lane = &e->lane[input->slot];
    if (!ifn_batch_lane_can_admit(lane->occupied, e->quiescent, e->poisoned))
        return ifn_batch_unlock(e, IFN_BUSY);
    if (lane->generation == UINT64_MAX)
        return ifn_batch_unlock(e, IFN_LIMIT);
    lane->generation++;
    lane->occupied = true;
    lane->terminal = lane->active = false;
    lane->input = *input;
    memset(&lane->result, 0, sizeof lane->result);
    lane->result.profile = e->config.profile;
    lane->result.generation.prompt_tokens = (uint32_t)input->token_count;
    lane->result.generation.last_token = -1;
    *ticket = (ifn_batch_ticket){lane->generation, input->slot};
    e->quiescent = false;
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    ifn_device_scope scope = {-1, NULL};
    int code = b->enter(b->context, s->weights->config.device, &scope);
    bool entered = code == 0;
    if (!code)
        code = ifn_batch2_cohort_clear(s, &e->cohort, e->arena, input->slot);
    if (!code)
        code = ifn_batch_prefill(e, input, 1, &rc);
    /* A first-token terminal/cancelled admission must leave an inert padded row. */
    if (!code && !rc && !lane->active)
        code = ifn_batch2_cohort_clear(s, &e->cohort, e->arena, input->slot);
    rc = ifn_batch_boundary(e, &scope, entered, code, rc);
    return ifn_batch_unlock(e, rc);
}

ifn_status ifn_batch_executor_step(ifn_batch_executor *e) {
    if (!e)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    if (!e->incremental || e->poisoned || !e->quiescent)
        return ifn_batch_unlock(e, IFN_BUSY);
    if (!ifn_batch_active(e))
        return ifn_batch_unlock(e, IFN_OK);
    e->quiescent = false;
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    ifn_device_scope scope = {-1, NULL};
    int code = b->enter(b->context, s->weights->config.device, &scope);
    bool entered = code == 0;
    ifn_status rc = IFN_OK;
    if (!code)
        code = ifn_batch_advance(e, &rc);
    rc = ifn_batch_boundary(e, &scope, entered, code, rc);
    return ifn_batch_unlock(e, rc);
}

static ifn_batch_lane *ifn_batch_lookup(ifn_batch_executor *e, ifn_batch_ticket ticket) {
    if (!ticket.generation || ticket.slot >= IFN_BATCH_WIDTH)
        return NULL;
    ifn_batch_lane *lane = &e->lane[ticket.slot];
    return ifn_batch_lane_matches(lane->occupied, lane->generation, ticket.generation) ? lane
                                                                                       : NULL;
}

ifn_status ifn_batch_executor_enqueue(ifn_batch_executor *e, const ifn_batch_input *input,
                                      ifn_batch_ticket *ticket) {
    if (!e || !input || !ticket)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    if (!e->prepared || !e->incremental || e->used || e->poisoned || !e->quiescent)
        return ifn_batch_unlock(e, IFN_BUSY);
    ifn_status rc = ifn_batch_inputs(e, input, 1);
    if (rc)
        return ifn_batch_unlock(e, rc);
    if (e->session->prefix.enabled || e->session->model.dspark.loaded)
        return ifn_batch_unlock(e, IFN_UNSUPPORTED);
    ifn_batch_lane *lane = &e->lane[input->slot];
    if (!ifn_batch_lane_can_admit(lane->occupied, e->quiescent, e->poisoned))
        return ifn_batch_unlock(e, IFN_BUSY);
    if (lane->generation == UINT64_MAX)
        return ifn_batch_unlock(e, IFN_LIMIT);
    lane->generation++;
    lane->occupied = lane->prefilling = true;
    lane->terminal = lane->active = false;
    lane->prefill = (ifn_prefill_cursor){0};
    lane->input = *input;
    memset(&lane->result, 0, sizeof lane->result);
    lane->result.profile = e->config.profile;
    lane->result.generation.prompt_tokens = (uint32_t)input->token_count;
    lane->result.generation.last_token = -1;
    *ticket = (ifn_batch_ticket){lane->generation, input->slot};
    return ifn_batch_unlock(e, IFN_OK);
}

ifn_status ifn_batch_executor_prefill_advance(ifn_batch_executor *e, ifn_batch_ticket ticket,
                                              bool *done) {
    if (done)
        *done = false;
    if (!e || !done)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    ifn_batch_lane *lane = ifn_batch_lookup(e, ticket);
    if (!lane)
        return ifn_batch_unlock(e, IFN_INVALID_ARGUMENT);
    if (e->poisoned || !e->quiescent || !lane->prefilling)
        return ifn_batch_unlock(e, IFN_BUSY);
    e->quiescent = false;
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    ifn_device_scope scope = {-1, NULL};
    int code = b->enter(b->context, s->weights->config.device, &scope);
    bool entered = code == 0;
    ifn_status rc = IFN_OK;
    if (!code) {
        ifn_batch_restore(e);
        ifn_batch2_bind(s, &e->inventory, lane->history);
        rc = ifn_session_prefill_slice_owned(s, &lane->prefill, lane->input.tokens,
                                             lane->input.token_count, &lane->token,
                                             lane->input.control);
        if (rc == IFN_CANCELLED) {
            lane->prefilling = false;
            ifn_batch_stop(lane, IFN_FINISH_CANCELLED, rc);
            rc = IFN_OK;
        } else if (!rc && lane->prefill.complete) {
            lane->position = s->position;
            code = b->copy(b->context,
                           (unsigned char *)e->arena + e->cohort.lane[ticket.slot].d_loopcd_cfg,
                           s->d_loopcd_cfg, sizeof(ifn_cuda_c_loop_cd_config), 2, s->stream);
            if (!code)
                code = b->sync(b->context, s->stream);
            if (!code) {
                lane->prefilling = false;
                lane->active = true;
                ifn_batch_emit(e, lane);
            }
        }
        if (!code && !rc && !lane->active)
            code = ifn_batch2_cohort_clear(s, &e->cohort, e->arena, ticket.slot);
    }
    rc = ifn_batch_boundary(e, &scope, entered, code, rc);
    if (!rc)
        *done = !lane->prefilling;
    return ifn_batch_unlock(e, rc);
}

ifn_status ifn_batch_executor_prefill_step(ifn_batch_executor *e, ifn_batch_ticket ticket) {
    bool done;
    return ifn_batch_executor_prefill_advance(e, ticket, &done);
}

ifn_status ifn_batch_executor_result(ifn_batch_executor *e, ifn_batch_ticket ticket,
                                     ifn_batch_result *out) {
    if (!e || !out)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    ifn_batch_lane *lane = ifn_batch_lookup(e, ticket);
    ifn_status rc = !lane ? IFN_INVALID_ARGUMENT : !lane->terminal ? IFN_BUSY : IFN_OK;
    if (!rc)
        *out = lane->result;
    return ifn_batch_unlock(e, rc);
}

ifn_status ifn_batch_executor_retire(ifn_batch_executor *e, ifn_batch_ticket ticket) {
    if (!e)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    ifn_batch_lane *lane = ifn_batch_lookup(e, ticket);
    ifn_status rc = !lane ? IFN_INVALID_ARGUMENT
                    : !ifn_batch_lane_can_retire(lane->terminal, e->quiescent, e->poisoned)
                        ? IFN_BUSY
                        : IFN_OK;
    if (!rc) {
        memset(&lane->input, 0, sizeof lane->input);
        lane->occupied = lane->terminal = lane->prefilling = false;
    }
    return ifn_batch_unlock(e, rc);
}

ifn_status ifn_batch_executor_run(ifn_batch_executor *e, const ifn_batch_input *input, size_t count,
                                  ifn_batch_result *out) {
    if (!e || !input || !out || !count || count > IFN_BATCH_WIDTH)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    if (!e->prepared || e->used || e->incremental || e->poisoned)
        return ifn_batch_unlock(e, IFN_BUSY);
    ifn_status validation = ifn_batch_inputs(e, input, count);
    if (validation)
        return ifn_batch_unlock(e, validation);
    ifn_session *s = e->session;
    e->used = true;
    atomic_store_explicit(&s->cancelled, false, memory_order_release);
    ifn_prefix_invalidate(s);
    s->prefix_info = (ifn_prefix_info)IFN_PREFIX_INFO_INIT;
    for (size_t i = 0; i < count; i++) {
        ifn_batch_lane *lane = &e->lane[input[i].slot];
        lane->input = input[i];
        lane->result.profile = e->config.profile;
        lane->result.generation.prompt_tokens = (uint32_t)input[i].token_count;
        lane->result.generation.last_token = -1;
    }
    ifn_status rc = IFN_OK;
    const ifn_weight_backend *b = &s->weights->backend;
    ifn_device_scope scope = {-1, NULL};
    int code = b->enter(b->context, s->weights->config.device, &scope);
    bool entered = code == 0;
    if (!code)
        code = ifn_batch_prefill(e, input, count, &rc);
    while (!code && rc == IFN_OK && ifn_batch_active(e))
        code = ifn_batch_advance(e, &rc);
    /* No callbacks or host destinations survive an unproved stream retirement. */
    int sync = entered ? b->sync(b->context, s->stream) : 0;
    if (!code)
        code = sync;
    if (scope.device >= 0) {
        int leave = ifn_batch_leave(e, &scope);
        if (!code)
            code = leave;
    }
    if (code)
        rc = ifn_batch_gpu(e, code);
    if (rc != IFN_OK) {
        e->poisoned = s->poisoned = true;
        for (size_t i = 0; i < count; i++)
            e->lane[input[i].slot].result.status = rc;
    }
    if (!sync)
        ifn_batch_restore(e);
    s->request_control = NULL;
    ifn_prefix_invalidate(s);
    for (size_t i = 0; i < count; i++)
        out[i] = e->lane[input[i].slot].result;
    return ifn_batch_unlock(e, rc);
}

ifn_status ifn_batch_executor_close(ifn_batch_executor **handle) {
    if (!handle)
        return IFN_INVALID_ARGUMENT;
    ifn_batch_executor *e = *handle;
    if (!e)
        return IFN_OK;
    if (!ifn_batch_lock(e))
        return IFN_BUSY;
    ifn_session *s = e->session;
    const ifn_weight_backend *b = &s->weights->backend;
    if (e->restore_pending) {
        int restore = b->leave(b->context, &e->restore_scope);
        if (restore)
            return ifn_batch_unlock(e, ifn_batch_gpu(e, restore));
        e->restore_pending = false;
    }
    ifn_device_scope scope = {-1, NULL};
    int code = b->enter(b->context, s->weights->config.device, &scope);
    if (!code)
        code = b->sync(b->context, s->stream);
    if (!code) {
        ifn_batch_restore(e);
        void **allocations[] = {&e->lane[0].history, &e->lane[1].history, &e->arena,
                                &e->device_positions, (void **)&e->norm};
        for (size_t i = 0; i < sizeof allocations / sizeof *allocations; i++)
            if (*allocations[i]) {
                int release = b->release(b->context, *allocations[i]);
                if (!release)
                    *allocations[i] = NULL;
                else if (!code)
                    code = release;
            }
    }
    if (scope.device >= 0) {
        int leave = ifn_batch_leave(e, &scope);
        if (!code)
            code = leave;
    }
    if (code)
        return ifn_batch_unlock(e, ifn_batch_gpu(e, code));
    ifn_prefix_invalidate(s);
    s->position = 0;
    s->request_control = NULL;
    atomic_flag_clear_explicit(&s->busy, memory_order_release);
    s->allocator.release(s->allocator.context, e);
    *handle = NULL;
    return IFN_OK;
}
