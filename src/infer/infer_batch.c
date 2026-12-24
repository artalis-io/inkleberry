/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Optional provider child, not a scheduler or transport adapter. */
#include "infer_mini.h"

struct ifn_infer_batch {
    ifn_infer_session *session;
    ifn_infer_batch_config_v1 config;
    ifn_infer_batch_member_v1 members[IFN_BATCH_WIDTH];
    ifn_batch_plan native_plan;
    ifn_batch_executor *native;
    ifn_batch_input inputs[IFN_BATCH_WIDTH];
    ifn_run_control controls[IFN_BATCH_WIDTH];
    ifn_batch_result results[IFN_BATCH_WIDTH];
    uint64_t host_charge, native_host_charge;
    uint32_t count, state;
    ifn_batch_ticket tickets[IFN_BATCH_WIDTH];
    uint64_t generation[IFN_BATCH_WIDTH]; /* public identity, independent of native tickets */
    bool incremental, refill, deferred, completed[IFN_BATCH_WIDTH], pending[IFN_BATCH_WIDTH];
};

bool ifn_infer_batch_compatible(const ifn_infer_session *s) {
    uint32_t kind = ifn_infer_batch_profile_kind(s);
    const ifn_infer_mini_session *lane = (const ifn_infer_mini_session *)s;
    return s->state == IFN_HANDLE_READY &&
           ifn_infer_mini_owner(s->model)->weights_config.mode == 2 && kind &&
           ((ifn_infer_mini_owner(s->model)->weights_config.with_mtp != 0) ==
            (kind == IFN_BATCH_PROFILE_MMA_MTP1_V1)) &&
           !lane->config.use_graphs && lane->config.kv_format == IFN_KV_FP8 &&
           !lane->cache_scope_bytes;
}

static ifn_status ifn_infer_batch_return(ifn_infer_session *s, ifn_status rc, uint32_t stage,
                                         ifn_infer_error_v1 *e) {
    ifn_infer_model_native_error(s->model, e, rc, stage);
    ifn_infer_unlock(&s->busy);
    return rc;
}

static ifn_status ifn_infer_batch_capabilities(ifn_infer_session *s,
                                               ifn_infer_batch_capabilities_v1 *out,
                                               ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_status rc = IFN_UNSUPPORTED;
    if (ifn_infer_batch_compatible(s)) {
        ifn_infer_batch_capabilities_v1 v = {0};
        v.min_members = 1;
        v.max_members = v.physical_width = IFN_BATCH_WIDTH;
        v.max_active_runs = 1;
        v.context_tokens = s->context_tokens;
        v.execution_profile = ifn_infer_text(s->profile);
        rc = ifn_infer_output(out, &v, sizeof v);
    }
    return ifn_infer_batch_return(s, rc, IFN_STAGE_VALIDATE, e);
}

static ifn_status ifn_infer_batch_defaults(ifn_infer_batch_config_v1 *out, ifn_infer_error_v1 *e) {
    if (!out || out->hdr.struct_size < sizeof *out ||
        out->hdr.struct_size > IFN_INFER_RECORD_MAX_BYTES)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid batch defaults");
    uint32_t capacity = out->hdr.struct_size;
    memset(out, 0, sizeof *out);
    out->hdr.struct_size = capacity;
    out->max_additional_owned_host_bytes = out->max_additional_owned_device_bytes = UINT64_MAX;
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}

/* Same prepared-request admission contract for fixed creation and later refill. */
static ifn_status ifn_infer_batch_member_check(ifn_infer_session *s,
                                               const ifn_infer_batch_member_v1 *member) {
    ifn_infer_request *r = member->request;
    if (!r || r->session != s || member->reserved ||
        (!member->emit && r->config.output_kind != IFN_OUTPUT_DISCARD))
        return IFN_INVALID_ARGUMENT;
    if (r->batch || atomic_load_explicit(&r->phase, memory_order_acquire) != IFN_REQUEST_PREPARED ||
        atomic_load_explicit(&r->running, memory_order_acquire))
        return IFN_BUSY;
    uint32_t kind = ifn_infer_batch_profile_kind(s);
    if (!kind || r->batch_profile != kind || ifn_infer_inkling_input(r)->decode.temperature != 0 ||
        ifn_infer_inkling_input(r)->decode.draft_tokens !=
            (kind == IFN_BATCH_PROFILE_MMA_MTP1_V1 ? 1u : 0u) ||
        ifn_infer_inkling_input(r)->decode.adaptive ||
        ifn_infer_inkling_input(r)->decode.prompt_lookup || ifn_infer_inkling_input(r)->scope_bytes)
        return IFN_UNSUPPORTED;
    return IFN_OK;
}

static ifn_status ifn_infer_batch_create(ifn_infer_session *s,
                                         const ifn_infer_batch_config_v1 *config,
                                         ifn_infer_array members, ifn_infer_batch **out,
                                         ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    ifn_status rc = ifn_infer_input(config, sizeof *config);
    if (rc || !out || !s || members.reserved || !members.count || members.count > IFN_BATCH_WIDTH ||
        !members.data || members.stride < sizeof(ifn_infer_batch_member_v1) ||
        members.count > SIZE_MAX / members.stride || !config->max_additional_owned_host_bytes ||
        !config->max_additional_owned_device_bytes ||
        config->max_additional_owned_device_bytes > SIZE_MAX ||
        config->free_device_headroom > SIZE_MAX)
        return ifn_infer_error(e, rc ? rc : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid batch arguments");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    if (s->batch)
        return ifn_infer_batch_return(s, IFN_BUSY, IFN_STAGE_VALIDATE, e);
    if (!ifn_infer_batch_compatible(s) || s->children == UINT32_MAX)
        return ifn_infer_batch_return(s, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE, e);
    ifn_infer_batch_member_v1 copied[IFN_BATCH_WIDTH];
    for (size_t i = 0; i < members.count; i++) {
        const unsigned char *p = (const unsigned char *)members.data + i * members.stride;
        memcpy(&copied[i], p, sizeof copied[i]);
        if (copied[i].hdr.struct_size > members.stride)
            return ifn_infer_batch_return(s, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, e);
        rc = ifn_infer_input(p, sizeof copied[i]);
        if (rc)
            return ifn_infer_batch_return(s, rc, IFN_STAGE_VALIDATE, e);
        rc = ifn_infer_batch_member_check(s, &copied[i]);
        if (rc)
            return ifn_infer_batch_return(s, rc, IFN_STAGE_VALIDATE, e);
        for (size_t j = 0; j < i; j++)
            if (copied[j].request == copied[i].request)
                return ifn_infer_batch_return(s, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, e);
    }
    ifn_batch_plan plan;
    rc = ifn_infer_batch_profile_kind(s) == IFN_BATCH_PROFILE_MMA_V1
             ? ifn_batch_executor_describe(ifn_infer_mini_lane(s)->native, &plan)
             : ifn_batch_executor_describe_profile(ifn_infer_mini_lane(s)->native,
                                                   ifn_infer_batch_profile_kind(s), &plan);
    uint64_t owner_charge = 0, native_charge = 0;
    if (!rc)
        rc = ifn_infer_nested_charge(sizeof(ifn_infer_batch), &owner_charge);
    if (!rc)
        rc = ifn_infer_nested_charge(plan.host_bytes, &native_charge);
    if (!rc && (owner_charge > UINT64_MAX - native_charge ||
                owner_charge + native_charge > config->max_additional_owned_host_bytes ||
                plan.additional_device_bytes > config->max_additional_owned_device_bytes ||
                plan.parent_device_bytes > s->device_budget ||
                plan.additional_device_bytes > s->device_budget - plan.parent_device_bytes))
        rc = IFN_LIMIT;
    if (rc)
        return ifn_infer_batch_return(s, rc, IFN_STAGE_VALIDATE, e);
    ifn_infer_batch *b = ifn_infer_alloc(&s->allocator, sizeof *b);
    if (!b)
        return ifn_infer_batch_return(s, IFN_OUT_OF_MEMORY, IFN_STAGE_VALIDATE, e);
    memset(b, 0, sizeof *b);
    b->session = s;
    b->config = *config;
    b->native_plan = plan;
    b->host_charge = owner_charge + native_charge;
    b->native_host_charge = native_charge;
    b->count = (uint32_t)members.count;
    for (unsigned i = 0; i < b->count; i++) {
        b->members[i] = copied[i];
        b->members[i].request->batch = b;
    }
    s->children++;
    s->batch = b;
    *out = b;
    return ifn_infer_batch_return(s, IFN_OK, IFN_STAGE_VALIDATE, e);
}

static ifn_status ifn_infer_batch_plan(ifn_infer_batch *b, ifn_infer_batch_memory_plan_v1 *out,
                                       ifn_infer_error_v1 *e) {
    if (!b)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "batch busy");
    ifn_infer_batch_memory_plan_v1 v = {0};
    v.additional_owned_host_bytes = b->host_charge;
    v.additional_owned_device_bytes = b->native_plan.additional_device_bytes;
    v.combined_owned_device_bytes = b->native_plan.combined_device_bytes;
    uint64_t live = atomic_load_explicit(&s->model->budget.live, memory_order_relaxed);
    uint64_t future = b->native ? 0 : b->native_host_charge;
    ifn_status rc = IFN_OK;
    if (live > UINT64_MAX - sizeof(ifn_infer_mini_model) ||
        live + sizeof(ifn_infer_mini_model) > UINT64_MAX - future)
        rc = IFN_LIMIT;
    else {
        v.combined_owned_host_bytes = sizeof(ifn_infer_mini_model) + live + future;
        v.unknown_fields = IFN_INFER_MEMORY_UNKNOWN_VENDOR;
        rc = ifn_infer_output(out, &v, sizeof v);
    }
    return ifn_infer_batch_return(s, rc, IFN_STAGE_VALIDATE, e);
}

static ifn_status ifn_infer_batch_info(ifn_infer_batch *b, ifn_infer_batch_info_v1 *out,
                                       ifn_infer_error_v1 *e) {
    if (!b)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "batch busy");
    ifn_infer_batch_info_v1 v = {0};
    v.state = b->state;
    v.member_count = b->count;
    if (b->refill) {
        v.member_count = 0;
        for (unsigned i = 0; i < b->count; i++)
            v.member_count += b->members[i].request != NULL;
    }
    v.physical_width = IFN_BATCH_WIDTH;
    v.cleanup_pending = b->native != NULL;
    v.execution_profile = ifn_infer_text(s->profile);
    return ifn_infer_batch_return(s, ifn_infer_output(out, &v, sizeof v), IFN_STAGE_VALIDATE, e);
}

static ifn_status ifn_infer_batch_prepare(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    if (!b)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_PREPARE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_PREPARE, "batch busy");
    if (b->state != IFN_BATCH_CREATED || s->state != IFN_HANDLE_READY)
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_PREPARE, e);
    ifn_infer_mini_lane(s)->cache_scope_bytes = 0;
    ifn_batch_config config = {ifn_infer_batch_profile_kind(s),
                               (size_t)b->config.max_additional_owned_device_bytes,
                               (size_t)b->config.free_device_headroom};
    ifn_status rc = ifn_batch_executor_create(ifn_infer_mini_lane(s)->native, &config, &b->native);
    if (!rc) {
        rc = ifn_batch_executor_prepare(b->native);
        if (rc)
            s->state = IFN_HANDLE_POISONED;
    }
    b->state = rc ? (rc == IFN_BUSY && !b->native ? IFN_BATCH_CREATED : IFN_BATCH_FAILED)
                  : IFN_BATCH_READY;
    return ifn_infer_batch_return(s, rc, IFN_STAGE_PREPARE, e);
}

static void ifn_infer_batch_start_member(ifn_infer_batch *b, unsigned i) {
    ifn_infer_request *r = b->members[i].request;
    ifn_infer_request_start(r, b->members[i].emit, b->members[i].context);
    b->controls[i] = (ifn_run_control){ifn_infer_request_cancelled, r, ifn_infer_request_prefilled};
    b->inputs[i] = (ifn_batch_input){r->batch_profile,
                                     i,
                                     r->tokens,
                                     r->token_count,
                                     (size_t)r->config.max_output_tokens,
                                     ifn_infer_request_token_event,
                                     r,
                                     &b->controls[i]};
}

static void ifn_infer_batch_start(ifn_infer_batch *b) {
    for (unsigned i = 0; i < b->count; i++)
        ifn_infer_batch_start_member(b, i);
}

static ifn_status ifn_infer_batch_run(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    if (!b)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_DECODE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_DECODE, "batch busy");
    if (b->state != IFN_BATCH_READY || s->state != IFN_HANDLE_READY)
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_DECODE, e);
    b->state = IFN_BATCH_RUNNING;
    ifn_infer_batch_start(b);
    ifn_status rc = ifn_batch_executor_run(b->native, b->inputs, b->count, b->results);
    if (rc)
        s->state = IFN_HANDLE_POISONED;
    for (unsigned i = 0; i < b->count; i++) {
        ifn_decode_stats stats = {0};
        stats.generation = b->results[i].generation;
        (void)ifn_infer_request_complete(b->members[i].request, &stats,
                                         rc ? rc : b->results[i].status, NULL);
    }
    b->state = IFN_BATCH_TERMINAL;
    return ifn_infer_batch_return(s, rc, IFN_STAGE_DECODE, e);
}

/* Publish only complete native lanes. A failure seals the remaining requests,
 * retaining attachments for physical close; published results stay immutable. */
static ifn_status ifn_infer_batch_publish(ifn_infer_batch *b, ifn_status rc) {
    bool ready[IFN_BATCH_WIDTH] = {false};
    if (!rc) {
        for (unsigned i = 0; i < b->count; i++) {
            if (!b->members[i].request || b->completed[i])
                continue;
            ifn_status got = ifn_batch_executor_result(b->native, b->tickets[i], &b->results[i]);
            if (got == IFN_BUSY)
                continue;
            if (got) {
                rc = got;
                break;
            }
            ready[i] = true;
        }
    }
    if (rc) {
        b->session->state = IFN_HANDLE_POISONED;
        b->state = IFN_BATCH_FAILED;
    }
    bool complete = true;
    for (unsigned i = 0; i < b->count; i++) {
        if (!b->members[i].request || b->completed[i])
            continue;
        if (!rc && !ready[i]) {
            complete = false;
            continue;
        }
        ifn_decode_stats stats = {0};
        stats.generation = b->results[i].generation;
        (void)ifn_infer_request_complete(b->members[i].request, &stats,
                                         rc ? rc : b->results[i].status, NULL);
        b->completed[i] = true;
    }
    if (!rc && complete)
        b->state = IFN_BATCH_TERMINAL;
    return rc;
}

static ifn_status ifn_infer_batch_begin_impl(ifn_infer_batch *b, ifn_infer_batch_ticket_v1 *tickets,
                                             uint32_t capacity, bool refill, bool deferred,
                                             ifn_infer_error_v1 *e) {
    if (!b)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_DECODE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_DECODE, "batch busy");
    if (refill && ifn_infer_batch_profile_kind(s) != IFN_BATCH_PROFILE_MMA_V1)
        return ifn_infer_batch_return(s, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE, e);
    if (refill && (!tickets || capacity < b->count))
        return ifn_infer_batch_return(s, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, e);
    unsigned initial = b->count;
    if (refill)
        memset(tickets, 0, initial * sizeof *tickets);
    if (b->state != IFN_BATCH_READY || s->state != IFN_HANDLE_READY)
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_DECODE, e);
    b->refill = refill;
    b->deferred = deferred;
    b->incremental = true;
    b->state = IFN_BATCH_RUNNING;
    ifn_infer_batch_start(b);
    for (unsigned i = 0; i < initial; i++)
        b->pending[i] = deferred;
    ifn_status rc =
        deferred ? ifn_batch_executor_begin_deferred(b->native, b->inputs, b->count, b->tickets)
                 : ifn_batch_executor_begin(b->native, b->inputs, b->count, b->tickets);
    if (refill) {
        for (unsigned i = 0; i < initial; i++) {
            b->generation[i] = 1;
            tickets[i] = (ifn_infer_batch_ticket_v1){1, i, 0};
        }
        b->count = IFN_BATCH_WIDTH;
    }
    rc = ifn_infer_batch_publish(b, rc);
    return ifn_infer_batch_return(s, rc, IFN_STAGE_DECODE, e);
}

static ifn_status ifn_infer_batch_begin(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_begin_impl(b, NULL, 0, false, false, e);
}

static ifn_status ifn_infer_batch_refill_begin(ifn_infer_batch *b,
                                               ifn_infer_batch_ticket_v1 *tickets,
                                               uint32_t capacity, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_begin_impl(b, tickets, capacity, true, false, e);
}

static ifn_status ifn_infer_batch_step_impl(ifn_infer_batch *b, bool refill, bool deferred,
                                            ifn_infer_error_v1 *e) {
    if (!b)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_DECODE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_DECODE, "batch busy");
    if (!b->incremental || b->refill != refill || b->deferred != deferred ||
        b->state != IFN_BATCH_RUNNING || s->state != IFN_HANDLE_READY)
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_DECODE, e);
    ifn_status rc = ifn_batch_executor_step(b->native);
    rc = ifn_infer_batch_publish(b, rc);
    return ifn_infer_batch_return(s, rc, IFN_STAGE_DECODE, e);
}

static ifn_status ifn_infer_batch_step(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_step_impl(b, false, false, e);
}

static ifn_status ifn_infer_batch_refill_step(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_step_impl(b, true, false, e);
}

static ifn_status ifn_infer_batch_retire_impl(ifn_infer_batch *b, uint32_t index,
                                              const ifn_infer_batch_ticket_v1 *ticket,
                                              bool deferred, ifn_infer_error_v1 *e) {
    if (!b || (ticket && (ticket->reserved || !ticket->generation)))
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE, "missing batch");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "batch busy");
    if (index >= b->count)
        return ifn_infer_batch_return(s, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE, e);
    if (b->deferred != deferred || b->refill != (ticket != NULL) ||
        (ticket && !ifn_infer_batch_ticket_matches(b->members[index].request != NULL,
                                                   b->generation[index], ticket->generation)))
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_CLOSE, e);
    if (!b->incremental || !b->members[index].request || s->state != IFN_HANDLE_READY ||
        (b->state != IFN_BATCH_RUNNING && b->state != IFN_BATCH_TERMINAL))
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_CLOSE, e);
    if (!b->completed[index])
        return ifn_infer_batch_return(s, IFN_INFER_NOT_READY, IFN_STAGE_CLOSE, e);
    ifn_status rc = ifn_batch_executor_retire(b->native, b->tickets[index]);
    if (!rc) {
        b->members[index].request->batch = NULL;
        memset(&b->members[index], 0, sizeof b->members[index]);
        memset(&b->inputs[index], 0, sizeof b->inputs[index]);
        memset(&b->controls[index], 0, sizeof b->controls[index]);
    } else {
        b->state = IFN_BATCH_FAILED;
        s->state = IFN_HANDLE_POISONED;
    }
    return ifn_infer_batch_return(s, rc, IFN_STAGE_CLOSE, e);
}

static ifn_status ifn_infer_batch_retire(ifn_infer_batch *b, uint32_t index,
                                         ifn_infer_error_v1 *e) {
    return ifn_infer_batch_retire_impl(b, index, NULL, false, e);
}

static ifn_status ifn_infer_batch_refill_retire(ifn_infer_batch *b,
                                                ifn_infer_batch_ticket_v1 ticket,
                                                ifn_infer_error_v1 *e) {
    return ifn_infer_batch_retire_impl(b, ticket.slot, &ticket, false, e);
}

static ifn_status ifn_infer_batch_admit_impl(ifn_infer_batch *b, uint32_t slot,
                                             const ifn_infer_batch_member_v1 *member,
                                             ifn_infer_batch_ticket_v1 *out, bool deferred,
                                             ifn_infer_error_v1 *e) {
    if (out)
        memset(out, 0, sizeof *out);
    ifn_status rc = ifn_infer_input(member, sizeof *member);
    if (!b || !out || slot >= IFN_BATCH_WIDTH || rc)
        return ifn_infer_error(e, rc ? rc : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid refill admission");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "batch busy");
    if (!b->refill || !b->incremental || b->deferred != deferred || s->state != IFN_HANDLE_READY ||
        (b->state != IFN_BATCH_RUNNING && b->state != IFN_BATCH_TERMINAL))
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_VALIDATE, e);
    if (b->members[slot].request)
        return ifn_infer_batch_return(s, IFN_BUSY, IFN_STAGE_VALIDATE, e);
    rc = ifn_infer_batch_member_check(s, member);
    if (rc)
        return ifn_infer_batch_return(s, rc, IFN_STAGE_VALIDATE, e);
    if (b->generation[slot] == UINT64_MAX)
        return ifn_infer_batch_return(s, IFN_LIMIT, IFN_STAGE_VALIDATE, e);
    /* Acceptance precedes native work. Never roll back a running request or its
     * concurrent cancellation state after an unexpected native rejection/error. */
    b->generation[slot]++;
    b->members[slot] = *member;
    b->members[slot].request->batch = b;
    b->completed[slot] = false;
    b->pending[slot] = deferred;
    memset(&b->results[slot], 0, sizeof b->results[slot]);
    memset(&b->tickets[slot], 0, sizeof b->tickets[slot]);
    b->state = IFN_BATCH_RUNNING;
    *out = (ifn_infer_batch_ticket_v1){b->generation[slot], slot, 0};
    ifn_infer_batch_start_member(b, slot);
    rc = deferred ? ifn_batch_executor_enqueue(b->native, &b->inputs[slot], &b->tickets[slot])
                  : ifn_batch_executor_admit(b->native, &b->inputs[slot], &b->tickets[slot]);
    rc = ifn_infer_batch_publish(b, rc);
    return ifn_infer_batch_return(s, rc, IFN_STAGE_PREFILL, e);
}

static ifn_status ifn_infer_batch_admit(ifn_infer_batch *b, uint32_t slot,
                                        const ifn_infer_batch_member_v1 *member,
                                        ifn_infer_batch_ticket_v1 *out, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_admit_impl(b, slot, member, out, false, e);
}

static ifn_status ifn_infer_batch_prefill_begin(ifn_infer_batch *b,
                                                ifn_infer_batch_ticket_v1 *tickets,
                                                uint32_t capacity, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_begin_impl(b, tickets, capacity, true, true, e);
}

static ifn_status ifn_infer_batch_prefill_step(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_step_impl(b, true, true, e);
}

static ifn_status ifn_infer_batch_enqueue(ifn_infer_batch *b, uint32_t slot,
                                          const ifn_infer_batch_member_v1 *member,
                                          ifn_infer_batch_ticket_v1 *out, ifn_infer_error_v1 *e) {
    return ifn_infer_batch_admit_impl(b, slot, member, out, true, e);
}

static ifn_status ifn_infer_batch_prefill_retire(ifn_infer_batch *b,
                                                 ifn_infer_batch_ticket_v1 ticket,
                                                 ifn_infer_error_v1 *e) {
    return ifn_infer_batch_retire_impl(b, ticket.slot, &ticket, true, e);
}

static ifn_status ifn_infer_batch_prefill(ifn_infer_batch *b, ifn_infer_batch_ticket_v1 ticket,
                                          uint32_t *done, ifn_infer_error_v1 *e) {
    if (done)
        *done = 0;
    if (!b || !done || ticket.reserved || !ticket.generation || ticket.slot >= IFN_BATCH_WIDTH)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_PREFILL,
                               "invalid prefill ticket");
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_PREFILL, "batch busy");
    unsigned slot = ticket.slot;
    if (!b->deferred || b->state != IFN_BATCH_RUNNING || s->state != IFN_HANDLE_READY ||
        !b->pending[slot] ||
        !ifn_infer_batch_ticket_matches(b->members[slot].request != NULL, b->generation[slot],
                                        ticket.generation))
        return ifn_infer_batch_return(s, IFN_INFER_INVALID_STATE, IFN_STAGE_PREFILL, e);
    bool complete = false;
    ifn_status rc = ifn_batch_executor_prefill_advance(b->native, b->tickets[slot], &complete);
    if (!rc) {
        b->pending[slot] = !complete;
        *done = complete;
    }
    rc = ifn_infer_batch_publish(b, rc);
    return ifn_infer_batch_return(s, rc, IFN_STAGE_PREFILL, e);
}

static ifn_status ifn_infer_batch_close(ifn_infer_batch **ptr, ifn_infer_error_v1 *e) {
    if (!ptr)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE, "missing handle pointer");
    ifn_infer_batch *b = *ptr;
    if (!b)
        return ifn_infer_error(e, IFN_OK, 0, NULL);
    ifn_infer_session *s = b->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "batch busy");
    b->state = IFN_BATCH_CLOSING;
    ifn_status rc = ifn_batch_executor_close(&b->native);
    if (rc) {
        s->state = IFN_HANDLE_POISONED;
        return ifn_infer_batch_return(s, rc, IFN_STAGE_CLOSE, e);
    }
    for (unsigned i = 0; i < b->count; i++) {
        ifn_infer_request *r = b->members[i].request;
        if (!r)
            continue;
        if (b->incremental && !b->completed[i]) {
            uint32_t disposition;
            (void)ifn_infer_request_cancel(r, &disposition, NULL);
            ifn_decode_stats stats = {0};
            (void)ifn_infer_request_complete(r, &stats, IFN_CANCELLED, NULL);
        }
        r->batch = NULL;
    }
    s->batch = NULL;
    s->children--;
    ifn_infer_free(&s->allocator, b);
    *ptr = NULL;
    return ifn_infer_batch_return(s, IFN_OK, IFN_STAGE_CLOSE, e);
}

const ifn_infer_batch_api_v1 ifn_infer_batch_api = {sizeof(ifn_infer_batch_api_v1),
                                                    1,
                                                    {0, 0},
                                                    ifn_infer_batch_capabilities,
                                                    ifn_infer_batch_defaults,
                                                    ifn_infer_batch_create,
                                                    ifn_infer_batch_plan,
                                                    ifn_infer_batch_info,
                                                    ifn_infer_batch_prepare,
                                                    ifn_infer_batch_run,
                                                    ifn_infer_batch_close};

const ifn_infer_batch_lifecycle_api_v1 ifn_infer_batch_lifecycle_api = {
    sizeof(ifn_infer_batch_lifecycle_api_v1),
    1,
    {0, 0},
    ifn_infer_batch_begin,
    ifn_infer_batch_step,
    ifn_infer_batch_retire};

const ifn_infer_batch_refill_api_v1 ifn_infer_batch_refill_api = {
    sizeof(ifn_infer_batch_refill_api_v1),
    1,
    {0, 0},
    ifn_infer_batch_refill_begin,
    ifn_infer_batch_refill_step,
    ifn_infer_batch_admit,
    ifn_infer_batch_refill_retire};

const ifn_infer_batch_prefill_api_v1 ifn_infer_batch_prefill_api = {
    sizeof(ifn_infer_batch_prefill_api_v1),
    1,
    {0, 0},
    ifn_infer_batch_prefill_begin,
    ifn_infer_batch_prefill_step,
    ifn_infer_batch_enqueue,
    ifn_infer_batch_prefill,
    ifn_infer_batch_prefill_retire};
