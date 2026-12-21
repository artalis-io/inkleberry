/* SPDX-License-Identifier: Apache-2.0 */
/* Private Small adapter. Both histories are reserved by session_prepare.
 * The child owns the session lease and borrows requests until retire/close. */
typedef struct {
    ifn_infer_batch_member_v1 member;
    uint64_t generation;
    bool started, native, done;
} ifn_small_slot;

struct ifn_infer_batch {
    ifn_infer_session *session;
    ifn_small_slot slots[2];
    uint64_t host_charge;
    uint32_t state;
    bool refill;
};

static ifn_status ifn_leave(ifn_infer_session *s, ifn_status rc, ifn_infer_error_v1 *e) {
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, rc, rc == IFN_GPU_ERROR ? IFN_STAGE_DECODE : IFN_STAGE_VALIDATE);
}

static ifn_status ifn_caps(ifn_infer_session *s, ifn_infer_batch_capabilities_v1 *out,
                           ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_batch_capabilities_v1 v = {.min_members = 1,
                                         .max_members = 2,
                                         .physical_width = 2,
                                         .max_active_runs = 1,
                                         .context_tokens = s->config.context_tokens,
                                         .execution_profile = ifn_infer_text(ifn_profile)};
    return ifn_leave(
        s, s->state == IFN_HANDLE_READY ? ifn_infer_output(out, &v, sizeof v) : IFN_INFER_NOT_READY,
        e);
}

static ifn_status ifn_child_defaults(ifn_infer_batch_config_v1 *out, ifn_infer_error_v1 *e) {
    if (!out || out->hdr.struct_size < sizeof *out ||
        out->hdr.struct_size > IFN_INFER_RECORD_MAX_BYTES)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    uint32_t n = out->hdr.struct_size;
    memset(out, 0, n);
    out->hdr.struct_size = n;
    out->max_additional_owned_host_bytes = out->max_additional_owned_device_bytes = UINT64_MAX;
    return ifn_reply(e, IFN_OK, 0);
}

static ifn_status ifn_member(ifn_infer_session *s, const ifn_infer_batch_member_v1 *m) {
    ifn_infer_request *r = m->request;
    if (!r || r->session != s || m->reserved ||
        (!m->emit && r->config.output_kind != IFN_OUTPUT_DISCARD))
        return IFN_INVALID_ARGUMENT;
    return r->batch || atomic_load(&r->phase) != IFN_REQUEST_PREPARED ? IFN_BUSY : IFN_OK;
}

static ifn_status ifn_child_create(ifn_infer_session *s, const ifn_infer_batch_config_v1 *cfg,
                                   ifn_infer_array members, ifn_infer_batch **out,
                                   ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    ifn_status rc = ifn_infer_input(cfg, sizeof *cfg);
    if (rc || !s || !out || members.reserved || !members.data || !members.count ||
        members.count > 2 || members.stride < sizeof(ifn_infer_batch_member_v1) ||
        members.stride > SIZE_MAX / members.count)
        return ifn_reply(e, rc ? rc : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (cfg->free_device_headroom)
        return ifn_reply(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    uint64_t charge;
    if (ifn_infer_nested_charge(sizeof(ifn_infer_batch), &charge) ||
        cfg->max_additional_owned_host_bytes < charge)
        return ifn_reply(e, IFN_LIMIT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    if (s->batch || s->state != IFN_HANDLE_READY)
        return ifn_leave(s, s->batch ? IFN_BUSY : IFN_INFER_NOT_READY, e);
    ifn_infer_batch v = {.session = s, .state = IFN_BATCH_CREATED, .host_charge = charge};
    for (size_t i = 0; i < members.count; i++) {
        const unsigned char *p = (const unsigned char *)members.data + i * members.stride;
        ifn_infer_batch_member_v1 *m = &v.slots[i].member;
        memcpy(m, p, sizeof *m);
        if (m->hdr.struct_size > members.stride)
            return ifn_leave(s, IFN_INVALID_ARGUMENT, e);
        rc = ifn_infer_input(p, sizeof *m);
        if (!rc)
            rc = ifn_member(s, m);
        if (rc || (i && m->request == v.slots[0].member.request))
            return ifn_leave(s, rc ? rc : IFN_INVALID_ARGUMENT, e);
    }
    ifn_infer_batch *b = ifn_infer_alloc(&s->allocator, sizeof *b);
    if (!b)
        return ifn_leave(s, IFN_OUT_OF_MEMORY, e);
    *b = v;
    for (size_t i = 0; i < members.count; i++)
        b->slots[i].member.request->batch = b;
    s->batch = *out = b;
    return ifn_leave(s, IFN_OK, e);
}

#define IFN_SMALL_ENTER(b)                                                                         \
    do {                                                                                           \
        if (!(b))                                                                                  \
            return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);                         \
        if (!ifn_infer_lock(&(b)->session->busy))                                                  \
            return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);                                     \
    } while (0)

static ifn_status ifn_child_plan(ifn_infer_batch *b, ifn_infer_batch_memory_plan_v1 *out,
                                 ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    const ifn_small_limits *p = &((ifn_small_session *)b->session)->plan.peak;
    ifn_infer_batch_memory_plan_v1 v = {
        .additional_owned_host_bytes = b->host_charge,
        .combined_owned_host_bytes = p->host + sizeof(ifn_small_session) + b->host_charge,
        .combined_owned_device_bytes = p->device[0] + p->device[1],
        .unknown_fields = IFN_INFER_MEMORY_UNKNOWN_DEVICE | IFN_INFER_MEMORY_UNKNOWN_VENDOR};
    return ifn_leave(b->session, ifn_infer_output(out, &v, sizeof v), e);
}

static ifn_status ifn_child_info(ifn_infer_batch *b, ifn_infer_batch_info_v1 *out,
                                 ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    ifn_infer_batch_info_v1 v = {.state = b->state,
                                 .physical_width = 2,
                                 .member_count =
                                     !!b->slots[0].member.request + !!b->slots[1].member.request,
                                 .execution_profile = ifn_infer_text(ifn_profile),
                                 .cleanup_pending = b->state == IFN_BATCH_FAILED};
    return ifn_leave(b->session, ifn_infer_output(out, &v, sizeof v), e);
}

static ifn_status ifn_child_prepare(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    if (b->state != IFN_BATCH_CREATED)
        return ifn_leave(b->session, IFN_INFER_INVALID_STATE, e);
    b->state = IFN_BATCH_READY;
    return ifn_leave(b->session, IFN_OK, e);
}

static void ifn_seal(ifn_small_slot *slot, ifn_status rc, bool eos) {
    ifn_infer_batch_member_v1 *m = &slot->member;
    if (!m->request || slot->done)
        return;
    if (!slot->started)
        ifn_infer_request_start(m->request, m->emit, m->context);
    ifn_decode_stats stats = {0};
    if (eos)
        stats.generation.finish_reason = IFN_FINISH_EOS;
    ifn_infer_request_publish(m->request, &stats, rc, NULL, NULL);
    slot->done = true;
}

static ifn_status ifn_child_fault(ifn_infer_batch *b) {
    b->session->state = IFN_HANDLE_POISONED;
    b->state = IFN_BATCH_FAILED;
    for (unsigned i = 0; i < 2; ++i)
        ifn_seal(b->slots + i, IFN_GPU_ERROR, false);
    return IFN_GPU_ERROR;
}

static void ifn_child_state(ifn_infer_batch *b) {
    b->state = IFN_BATCH_TERMINAL;
    for (unsigned i = 0; i < 2; i++)
        if (b->slots[i].member.request && !b->slots[i].done)
            b->state = IFN_BATCH_RUNNING;
}

static void ifn_deliver(ifn_small_slot *slot, int32_t id) {
    ifn_infer_request *r = slot->member.request;
    if (ifn_infer_request_cancelled(r) || !ifn_infer_request_token_event(r, id) || id == 200006 ||
        atomic_load(&r->generated) == r->config.max_output_tokens)
        ifn_seal(slot, IFN_OK, id == 200006);
}

static bool ifn_peer_ready(void *ctx) {
    ifn_small_slot *peer = ctx;
    if (!peer->done && ifn_infer_request_cancelled(peer->member.request))
        ifn_seal(peer, IFN_CANCELLED, false);
    return !peer->done;
}

static void ifn_peer_emit(void *ctx, int32_t id) {
    ifn_deliver(ctx, id);
}

static ifn_status ifn_child_prompt(ifn_infer_batch *b, unsigned i,
                                   ifn_infer_batch_ticket_v1 *ticket, bool advance_peer) {
    ifn_small_slot *slot = b->slots + i;
    ifn_infer_request *r = slot->member.request;
    ++slot->generation;
    if (ticket)
        *ticket = (ifn_infer_batch_ticket_v1){slot->generation, i, 0};
    ifn_infer_request_start(r, slot->member.emit, slot->member.context);
    slot->started = true;
    if (ifn_infer_request_cancelled(r)) {
        ifn_seal(slot, IFN_CANCELLED, false);
    } else {
        /* Only the ticketed path may opt into extra callbacks. */
        ifn_small_slot *peer = b->slots + (1 - i);
        const ifn_small_peer_sink sink = {peer, ifn_peer_ready, ifn_peer_emit};
        int32_t id;
        ifn_status rc =
            ifn_small_worker_admit(((ifn_small_session *)b->session)->worker, i, r->tokens,
                                   r->token_count, r->config.max_output_tokens, &id,
                                   advance_peer && peer->native && !peer->done ? &sink : NULL,
                                   ifn_infer_request_cancelled, r);
        if (rc == IFN_CANCELLED && ifn_infer_request_cancelled(r)) {
            /* The public ticket still needs retirement, but no native lane attached. */
            ifn_seal(slot, rc, false);
        } else if (rc) {
            return ifn_child_fault(b);
        } else {
            slot->native = true;
            ifn_infer_request_prefilled(r, r->token_count);
            ifn_deliver(slot, id);
        }
    }
    ifn_child_state(b);
    return IFN_OK;
}

static ifn_status ifn_child_tick(ifn_infer_batch *b) {
    unsigned mask = 0;
    for (unsigned i = 0; i < 2; ++i) {
        ifn_small_slot *slot = b->slots + i;
        if (!slot->member.request || slot->done)
            continue;
        if (ifn_infer_request_cancelled(slot->member.request))
            ifn_seal(slot, IFN_CANCELLED, false);
        else
            mask |= 1u << i;
    }
    int32_t ids[2] = {0};
    if (mask && ifn_small_worker_tick(((ifn_small_session *)b->session)->worker, mask, ids))
        return ifn_child_fault(b);
    for (unsigned i = 0; i < 2; ++i)
        if (mask & (1u << i))
            ifn_deliver(b->slots + i, ids[i]);
    ifn_child_state(b);
    return IFN_OK;
}

static ifn_status ifn_begin_small(ifn_infer_batch *b, ifn_infer_batch_ticket_v1 *tickets,
                                  uint32_t capacity, ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    unsigned n = b->slots[1].member.request ? 2 : 1;
    if (!tickets || capacity < n)
        return ifn_leave(b->session, IFN_INVALID_ARGUMENT, e);
    memset(tickets, 0, n * sizeof *tickets);
    if (b->state != IFN_BATCH_READY)
        return ifn_leave(b->session, IFN_INFER_INVALID_STATE, e);
    b->refill = true;
    ifn_status rc = IFN_OK;
    bool interleave = false;
#ifdef IFN_SMALL_INTERLEAVE_START
    /* Both requests are retained until retirement. Slot zero is already
     * attached while slot one loads, just as on explicit refill. */
    interleave = true;
#endif
    for (unsigned i = 0; i < n && !rc; i++)
        rc = ifn_child_prompt(b, i, tickets + i, interleave && i == 1);
    return ifn_leave(b->session, rc, e);
}

static ifn_status ifn_step_small(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    if (!b->refill || b->state != IFN_BATCH_RUNNING)
        return ifn_leave(b->session, IFN_INFER_INVALID_STATE, e);
    return ifn_leave(b->session, ifn_child_tick(b), e);
}

static ifn_status ifn_run_child(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    if (b->state != IFN_BATCH_READY)
        return ifn_leave(b->session, IFN_INFER_INVALID_STATE, e);
    ifn_status rc = IFN_OK;
    for (unsigned i = 0; i < 2 && !rc; i++)
        if (b->slots[i].member.request)
            rc = ifn_child_prompt(b, i, NULL, false);
    while (!rc && b->state == IFN_BATCH_RUNNING)
        rc = ifn_child_tick(b);
    return ifn_leave(b->session, rc, e);
}

static ifn_status ifn_admit_small(ifn_infer_batch *b, uint32_t i,
                                  const ifn_infer_batch_member_v1 *m,
                                  ifn_infer_batch_ticket_v1 *ticket, ifn_infer_error_v1 *e) {
    if (ticket)
        *ticket = (ifn_infer_batch_ticket_v1){0};
    IFN_SMALL_ENTER(b);
    if (!ticket || i >= 2)
        return ifn_leave(b->session, IFN_INVALID_ARGUMENT, e);
    ifn_small_slot *slot = b->slots + i;
    if (!b->refill || (b->state != IFN_BATCH_RUNNING && b->state != IFN_BATCH_TERMINAL))
        return ifn_leave(b->session, IFN_INFER_INVALID_STATE, e);
    if (slot->member.request)
        return ifn_leave(b->session, IFN_BUSY, e);
    if (slot->generation == UINT64_MAX)
        return ifn_leave(b->session, IFN_LIMIT, e);
    ifn_status rc = ifn_infer_input(m, sizeof *m);
    if (!rc)
        rc = ifn_member(b->session, m);
    if (!rc) {
        slot->member = *m;
        m->request->batch = b;
        rc = ifn_child_prompt(b, i, ticket, true);
    }
    return ifn_leave(b->session, rc, e);
}

static void ifn_release_slot(ifn_small_slot *slot) {
    if (slot->member.request)
        slot->member.request->batch = NULL;
    *slot = (ifn_small_slot){.generation = slot->generation};
}

static ifn_status ifn_retire_small(ifn_infer_batch *b, ifn_infer_batch_ticket_v1 t,
                                   ifn_infer_error_v1 *e) {
    IFN_SMALL_ENTER(b);
    if (t.slot >= 2 || t.reserved)
        return ifn_leave(b->session, IFN_INVALID_ARGUMENT, e);
    ifn_small_slot *slot = b->slots + t.slot;
    if (!b->refill || b->state == IFN_BATCH_FAILED || !slot->done || !slot->member.request ||
        t.generation != slot->generation)
        return ifn_leave(b->session, IFN_INFER_INVALID_STATE, e);
    if (slot->native && ifn_small_worker_drop(((ifn_small_session *)b->session)->worker, t.slot))
        return ifn_leave(b->session, ifn_child_fault(b), e);
    ifn_release_slot(slot);
    return ifn_leave(b->session, IFN_OK, e);
}

static ifn_status ifn_close_child(ifn_infer_batch **ptr, ifn_infer_error_v1 *e) {
    if (!ptr || !*ptr)
        return ifn_reply(e, ptr ? IFN_OK : IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE);
    ifn_infer_batch *b = *ptr;
    IFN_SMALL_ENTER(b);
    ifn_infer_session *s = b->session;
    ifn_small_worker **w = &((ifn_small_session *)s)->worker;
    if (b->state == IFN_BATCH_FAILED) {
        if (ifn_small_worker_close(w))
            return ifn_leave(s, IFN_GPU_ERROR, e);
    } else {
        for (unsigned i = 0; i < 2; ++i) {
            ifn_small_slot *slot = b->slots + i;
            if (slot->native && ifn_small_worker_drop(*w, i))
                return ifn_leave(s, ifn_child_fault(b), e);
            if (slot->started)
                ifn_seal(slot, IFN_CANCELLED, false);
        }
    }
    for (unsigned i = 0; i < 2; ++i)
        ifn_release_slot(b->slots + i);
    s->batch = NULL;
    *ptr = NULL;
    ifn_infer_free(&s->allocator, b);
    return ifn_leave(s, IFN_OK, e);
}

#undef IFN_SMALL_ENTER

static const ifn_infer_batch_api_v1 ifn_small_batches = {sizeof(ifn_infer_batch_api_v1),
                                                         1,
                                                         {0},
                                                         ifn_caps,
                                                         ifn_child_defaults,
                                                         ifn_child_create,
                                                         ifn_child_plan,
                                                         ifn_child_info,
                                                         ifn_child_prepare,
                                                         ifn_run_child,
                                                         ifn_close_child};
static const ifn_infer_batch_refill_api_v1 ifn_small_refills = {
    sizeof(ifn_infer_batch_refill_api_v1),
    1,
    {0},
    ifn_begin_small,
    ifn_step_small,
    ifn_admit_small,
    ifn_retire_small};
