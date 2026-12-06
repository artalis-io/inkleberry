/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Public batch provider double. Only lifecycle evidence; never a GPU benchmark. */
#ifndef IFN_SERVING_BATCH_PROVIDER_H
#define IFN_SERVING_BATCH_PROVIDER_H
#include "serving_provider.h"

struct ifn_infer_batch {
    ifn_infer_batch_member_v1 members[2];
    unsigned count;
    bool started, sliced, pending[2];
    unsigned slices[2];
    uint64_t generation[2];
};

static ifn_infer_batch *ifn_serving_batch_owned;
static unsigned ifn_serving_batch_last_prefill, ifn_serving_batch_last_operation;
static unsigned ifn_serving_batch_close_fail, ifn_serving_batch_prepare_fail;
static unsigned ifn_serving_batch_events[2], ifn_serving_batch_runs;
static ifn_infer_extension_v1 ifn_serving_batch_extension;
static ifn_infer_batch_request_v1 ifn_serving_batch_profile;

static ifn_status ifn_serving_batch_caps(ifn_infer_session *s, ifn_infer_batch_capabilities_v1 *v,
                                         ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    v->min_members = 1;
    v->max_active_runs = 1;
    v->context_tokens = 8192;
    v->max_members = v->physical_width = 2;
    v->execution_profile = (ifn_infer_bytes){IFN_INFER_BATCH_PROFILE_MMA_V1,
                                             sizeof(IFN_INFER_BATCH_PROFILE_MMA_V1) - 1};
    return IFN_OK;
}

static ifn_status ifn_serving_batch_defaults(ifn_infer_batch_config_v1 *v, ifn_infer_error_v1 *e) {
    (void)e;
    v->max_additional_owned_device_bytes = v->max_additional_owned_host_bytes = UINT64_MAX;
    return IFN_OK;
}

static ifn_status ifn_serving_batch_create(ifn_infer_session *s, const ifn_infer_batch_config_v1 *c,
                                           ifn_infer_array a, ifn_infer_batch **out,
                                           ifn_infer_error_v1 *e) {
    (void)s;
    (void)c;
    (void)e;
    assert(!ifn_serving_batch_owned && a.count && a.count <= 2);
    *out = calloc(1, sizeof **out);
    assert(*out);
    (*out)->count = (unsigned)a.count;
    for (unsigned i = 0; i < a.count; i++)
        memcpy(&(*out)->members[i], (const char *)a.data + i * a.stride, sizeof(*out)->members[i]);
    ifn_serving_batch_owned = *out;
    return IFN_OK;
}

static ifn_status ifn_serving_batch_prepare(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    (void)b;
    if (ifn_serving_batch_prepare_fail) {
        if (e)
            e->status = IFN_GPU_ERROR;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

static bool ifn_serving_batch_http;

static ifn_status ifn_serving_batch_request_create(ifn_infer_session *session,
                                                   const ifn_infer_input_v1 *in,
                                                   const ifn_infer_request_config_v1 *config,
                                                   ifn_infer_request **out,
                                                   ifn_infer_error_v1 *error) {
    if (!config->extensions.count || config->temperature != 0) {
        *out = NULL;
        if (error)
            error->status = IFN_UNSUPPORTED;
        return IFN_UNSUPPORTED;
    }
    if (in->kind == IFN_INPUT_CHAT && in->messages.count) {
        const ifn_infer_message_v1 *m = in->messages.data;
        if (m->content.bytes == 13 && !memcmp(m->content.data, "reject-native", 13)) {
            *out = NULL;
            error->status = IFN_INVALID_ARGUMENT;
            return IFN_INVALID_ARGUMENT;
        }
    }
    ifn_status rc = ifn_serving_test_create(session, in, config, out, error);
    if (rc || !ifn_serving_batch_http)
        return rc;
    strcpy((*out)->batch_text, "ok");
    (*out)->batch_events = 3;
    if (in->kind == IFN_INPUT_CHAT && in->messages.count) {
        const ifn_infer_message_v1 *m = in->messages.data;
        size_t n = m->content.bytes < 127 ? (size_t)m->content.bytes : 127;
        memcpy((*out)->batch_text, m->content.data, n);
        (*out)->batch_text[n] = 0;
        if (!strcmp((*out)->batch_text, "paced") || !strcmp((*out)->batch_text, "slow"))
            (*out)->batch_events = 200;
    }
    return rc;
}

static ifn_status ifn_serving_batch_run(ifn_infer_batch *b, ifn_infer_error_v1 *e) {
    (void)b;
    (void)e;
    assert(!"HTTP throughput must use the incremental lifecycle");
    return IFN_UNSUPPORTED;
}

enum {
    IFN_TEST_BATCH_CONTINUE = 128,
    IFN_TEST_BATCH_CLOSE = 256,
    IFN_TEST_BATCH_AFTER_REFILL = 512,
    IFN_TEST_PREFILL = 1024
};

static unsigned ifn_serving_batch_retire_fail;
static unsigned ifn_serving_batch_admit_fail, ifn_serving_batch_admissions;
static bool ifn_serving_batch_no_refill;
static bool ifn_serving_batch_no_lifecycle;

static void ifn_serving_batch_advance(ifn_infer_batch *b) {
    for (unsigned i = 0; i < b->count; i++) {
        ifn_infer_batch_member_v1 *member = &b->members[i];
        ifn_infer_request *r = member->request;
        if (!r || b->pending[i] || atomic_load(&r->sealed))
            continue;
        unsigned limit = ifn_serving_batch_http ? r->batch_events : ifn_serving_batch_events[i];
        if (!atomic_load(&r->cancelled) && r->result.generated_tokens < limit) {
            char text[] = "ok";
            ifn_infer_event_v1 v;
            IFN_INFER_INIT(v);
            v.kind = IFN_EVENT_CONTENT;
            v.sequence = r->result.generated_tokens++;
            v.text = ifn_serving_batch_http
                         ? (ifn_infer_bytes){r->batch_text, strlen(r->batch_text)}
                         : (ifn_infer_bytes){text, 2};
            if (member->emit(member->context, &v) != IFN_CALLBACK_CONTINUE)
                atomic_store(&r->cancelled, true);
        }
        if (atomic_load(&r->cancelled) || r->result.generated_tokens >= limit) {
            r->result.status = atomic_load(&r->cancelled) ? IFN_CANCELLED : IFN_OK;
            r->result.finish_reason =
                atomic_load(&r->cancelled) ? IFN_FINISH_CANCELLED_V1 : IFN_FINISH_EOS_V1;
            atomic_store(&r->sealed, true);
        }
    }
    if (ifn_serving_batch_http) {
        struct timespec delay = {0, 1000000};
        nanosleep(&delay, NULL);
    }
}

static ifn_status ifn_serving_batch_begin(ifn_infer_batch *b, ifn_infer_error_v1 *error) {
    (void)error;
    ifn_serving_test *t = ifn_serving_test_current;
    ifn_serving_batch_runs++;
    assert(atomic_fetch_add(&t->active, 1) == 0);
    ifn_serving_test_pause(t, IFN_TEST_RUN);
    b->started = true;
    for (unsigned i = 0; i < b->count; i++) {
        IFN_INFER_INIT(b->members[i].request->result);
        b->members[i].request->result.input_tokens = 12;
    }
    if (b->sliced) {
        for (unsigned i = 0; i < b->count; i++)
            b->pending[i] = true;
    } else
        ifn_serving_batch_advance(b);
    assert(atomic_fetch_sub(&t->active, 1) == 1);
    return IFN_OK;
}

static ifn_status ifn_serving_batch_step(ifn_infer_batch *b, ifn_infer_error_v1 *error) {
    if (b->sliced)
        ifn_serving_batch_last_operation = 2;
    (void)error;
    ifn_serving_test *t = ifn_serving_test_current;
    assert(b->started && atomic_fetch_add(&t->active, 1) == 0);
    bool terminal = false;
    for (unsigned i = 0; i < b->count; i++)
        terminal |= !b->members[i].request ||
                    (b->members[i].request && atomic_load(&b->members[i].request->sealed));
    if (!b->sliced || terminal || ifn_serving_batch_admissions)
        ifn_serving_test_pause(t, IFN_TEST_BATCH_CONTINUE);
    if (ifn_serving_batch_admissions && (!b->sliced || terminal))
        ifn_serving_test_pause(t, IFN_TEST_BATCH_AFTER_REFILL);
    ifn_serving_batch_advance(b);
    assert(atomic_fetch_sub(&t->active, 1) == 1);
    return IFN_OK;
}

static ifn_status ifn_serving_batch_retire_member(ifn_infer_batch *b, uint32_t i,
                                                  ifn_infer_error_v1 *error) {
    assert(i < b->count && b->members[i].request);
    assert(atomic_load(&b->members[i].request->sealed));
    if (ifn_serving_batch_retire_fail) {
        ifn_serving_batch_retire_fail--;
        if (error)
            error->status = IFN_GPU_ERROR;
        return IFN_GPU_ERROR;
    }
    memset(&b->members[i], 0, sizeof b->members[i]);
    return IFN_OK;
}

static ifn_status ifn_serving_batch_result(const ifn_infer_request *r, ifn_infer_result_v1 *out,
                                           ifn_infer_error_v1 *error) {
    if (!atomic_load(&r->sealed))
        return IFN_INFER_NOT_READY;
    return ifn_serving_test_result(r, out, error);
}

static const ifn_infer_batch_lifecycle_api_v1 ifn_serving_batch_lifecycle = {
    sizeof(ifn_infer_batch_lifecycle_api_v1),
    1,
    {0, 0},
    ifn_serving_batch_begin,
    ifn_serving_batch_step,
    ifn_serving_batch_retire_member};

static ifn_status ifn_serving_batch_close(ifn_infer_batch **b, ifn_infer_error_v1 *e) {
    if (!*b)
        return IFN_OK;
    ifn_serving_test_pause(ifn_serving_test_current, IFN_TEST_BATCH_CLOSE);
    if (ifn_serving_batch_close_fail) {
        ifn_serving_batch_close_fail--;
        if (e)
            e->status = IFN_GPU_ERROR;
        return IFN_GPU_ERROR;
    }
    assert(*b == ifn_serving_batch_owned);
    for (unsigned i = 0; i < (*b)->count; i++) {
        ifn_infer_request *r = (*b)->members[i].request;
        if (r && !atomic_load(&r->sealed)) {
            r->result.status = IFN_CANCELLED;
            r->result.finish_reason = IFN_FINISH_CANCELLED_V1;
            atomic_store(&r->sealed, true);
        }
    }
    free(*b);
    *b = ifn_serving_batch_owned = NULL;
    return IFN_OK;
}

static ifn_status ifn_serving_batch_request_close(ifn_infer_request **r, ifn_infer_error_v1 *e) {
    if (ifn_serving_batch_owned)
        for (unsigned i = 0; i < ifn_serving_batch_owned->count; i++)
            assert(*r != ifn_serving_batch_owned->members[i].request);
    return ifn_serving_test_close(r, e);
}

static const ifn_infer_batch_api_v1 ifn_serving_batch_api = {.struct_size =
                                                                 sizeof(ifn_infer_batch_api_v1),
                                                             .version = 1,
                                                             .capabilities = ifn_serving_batch_caps,
                                                             .defaults = ifn_serving_batch_defaults,
                                                             .create = ifn_serving_batch_create,
                                                             .prepare = ifn_serving_batch_prepare,
                                                             .run = ifn_serving_batch_run,
                                                             .close = ifn_serving_batch_close};

static ifn_status ifn_serving_batch_refill_begin(ifn_infer_batch *b,
                                                 ifn_infer_batch_ticket_v1 *tickets,
                                                 uint32_t capacity, ifn_infer_error_v1 *e) {
    assert(capacity >= b->count);
    for (unsigned i = 0; i < b->count; i++) {
        b->generation[i] = 1;
        tickets[i] = (ifn_infer_batch_ticket_v1){1, i, 0};
    }
    ifn_status rc = ifn_serving_batch_begin(b, e);
    b->count = 2;
    return rc;
}

static ifn_status ifn_serving_batch_refill_retire(ifn_infer_batch *b,
                                                  ifn_infer_batch_ticket_v1 ticket,
                                                  ifn_infer_error_v1 *e) {
    assert(ticket.slot < 2 && ticket.generation == b->generation[ticket.slot]);
    return ifn_serving_batch_retire_member(b, ticket.slot, e);
}

static ifn_status ifn_serving_batch_refill_admit(ifn_infer_batch *b, uint32_t slot,
                                                 const ifn_infer_batch_member_v1 *member,
                                                 ifn_infer_batch_ticket_v1 *ticket,
                                                 ifn_infer_error_v1 *e) {
    assert(slot < 2 && !b->members[slot].request);
    ifn_serving_batch_admissions++;
    if (ifn_serving_batch_admit_fail == 1)
        return IFN_GPU_ERROR;
    b->members[slot] = *member;
    b->generation[slot]++;
    *ticket = (ifn_infer_batch_ticket_v1){b->generation[slot], slot, 0};
    IFN_INFER_INIT(member->request->result);
    member->request->result.input_tokens = 12;
    if (ifn_serving_batch_admit_fail) {
        if (e)
            e->status = IFN_GPU_ERROR;
        return IFN_GPU_ERROR;
    }
    if (b->sliced) {
        b->pending[slot] = true;
        b->slices[slot] = 0;
        return IFN_OK;
    }
    /* Do not advance the peer during synchronous first-token admission. */
    ifn_infer_batch_member_v1 peer = b->members[1 - slot];
    memset(&b->members[1 - slot], 0, sizeof peer);
    ifn_serving_batch_advance(b);
    b->members[1 - slot] = peer;
    return IFN_OK;
}

static const ifn_infer_batch_refill_api_v1 ifn_serving_batch_refill = {
    sizeof(ifn_infer_batch_refill_api_v1),
    1,
    {0, 0},
    ifn_serving_batch_refill_begin,
    ifn_serving_batch_step,
    ifn_serving_batch_refill_admit,
    ifn_serving_batch_refill_retire};

static bool ifn_serving_batch_no_prefill;
static unsigned ifn_serving_batch_prefill_fail;

static ifn_status ifn_serving_batch_prefill_begin(ifn_infer_batch *b,
                                                  ifn_infer_batch_ticket_v1 *tickets,
                                                  uint32_t capacity, ifn_infer_error_v1 *e) {
    b->sliced = true;
    ifn_serving_batch_last_prefill = 1;
    ifn_serving_batch_last_operation = 2;
    return ifn_serving_batch_refill_begin(b, tickets, capacity, e);
}

static ifn_status ifn_serving_batch_prefill(ifn_infer_batch *b, ifn_infer_batch_ticket_v1 ticket,
                                            uint32_t *done, ifn_infer_error_v1 *e) {
    (void)e;
    unsigned lane = ticket.slot;
    assert(lane < 2 && ticket.generation == b->generation[lane] && b->pending[lane]);
    *done = 0;
    assert(ifn_serving_batch_last_operation == 2); /* ready-decode opportunity */
    if (b->pending[0] && b->pending[1])
        assert(lane == 1 - ifn_serving_batch_last_prefill);
    ifn_serving_batch_last_prefill = ifn_serving_batch_last_operation = lane;
    ifn_serving_test *t = ifn_serving_test_current;
    assert(atomic_fetch_add(&t->active, 1) == 0);
    ifn_serving_test_pause(t, IFN_TEST_PREFILL);
    if (ifn_serving_batch_prefill_fail) {
        assert(atomic_fetch_sub(&t->active, 1) == 1);
        return IFN_GPU_ERROR;
    }
    b->slices[lane]++;
    if (b->slices[lane] == 3 || atomic_load(&b->members[lane].request->cancelled)) {
        b->pending[lane] = false;
        ifn_infer_batch_member_v1 peer = b->members[1 - lane];
        memset(&b->members[1 - lane], 0, sizeof peer);
        ifn_serving_batch_advance(b);
        b->members[1 - lane] = peer;
        *done = 1;
    }
    assert(atomic_fetch_sub(&t->active, 1) == 1);
    return IFN_OK;
}

static const ifn_infer_batch_prefill_api_v1 ifn_serving_batch_prefill_api = {
    sizeof(ifn_infer_batch_prefill_api_v1),
    1,
    {0, 0},
    ifn_serving_batch_prefill_begin,
    ifn_serving_batch_step,
    ifn_serving_batch_refill_admit,
    ifn_serving_batch_prefill,
    ifn_serving_batch_refill_retire};

static ifn_status ifn_serving_batch_query(uint64_t id, uint32_t version, const void **out,
                                          ifn_infer_error_v1 *e) {
    (void)e;
    *out = NULL;
    if (version <= 1 && id == IFN_INFER_EXT_BATCH_API)
        *out = &ifn_serving_batch_api;
    if (version <= 1 && id == IFN_INFER_EXT_BATCH_LIFECYCLE_API && !ifn_serving_batch_no_lifecycle)
        *out = &ifn_serving_batch_lifecycle;
    if (version <= 1 && id == IFN_INFER_EXT_BATCH_REFILL_API && !ifn_serving_batch_no_refill)
        *out = &ifn_serving_batch_refill;
    if (version <= 1 && id == IFN_INFER_EXT_BATCH_PREFILL_API && !ifn_serving_batch_no_prefill)
        *out = &ifn_serving_batch_prefill_api;
    return *out ? IFN_OK : IFN_UNSUPPORTED;
}

static ifn_status ifn_serving_batch_no_singleton(ifn_infer_request *r, ifn_infer_emit_fn f, void *c,
                                                 ifn_infer_error_v1 *e) {
    (void)r;
    (void)f;
    (void)c;
    (void)e;
    assert(!"throughput used singleton request_run");
    return IFN_UNSUPPORTED;
}

static ifn_infer_api_v1 ifn_serving_batch_provider;

static void ifn_serving_batch_setup(void) {
    ifn_serving_batch_provider = ifn_serving_test_api;
    ifn_serving_batch_provider.query_extension = ifn_serving_batch_query;
    ifn_serving_batch_provider.request_create = ifn_serving_batch_request_create;
    ifn_serving_batch_provider.request_run = ifn_serving_batch_no_singleton;
    ifn_serving_batch_provider.request_close = ifn_serving_batch_request_close;
    ifn_serving_batch_provider.request_result = ifn_serving_batch_result;
    ifn_serving_batch_http = ifn_serving_batch_no_lifecycle = false;
    ifn_serving_batch_retire_fail = 0;
    ifn_serving_batch_admit_fail = ifn_serving_batch_admissions = 0;
    ifn_serving_batch_no_refill = false;
    ifn_serving_batch_no_prefill = false;
    ifn_serving_batch_prefill_fail = 0;
    ifn_serving_batch_close_fail = ifn_serving_batch_prepare_fail = ifn_serving_batch_runs = 0;
    ifn_serving_batch_events[0] = ifn_serving_batch_events[1] = 3;
    assert(!ifn_serving_batch_owned);
    IFN_INFER_INIT(ifn_serving_batch_profile);
    ifn_serving_batch_profile.execution_profile = (ifn_infer_bytes){
        IFN_INFER_BATCH_PROFILE_MMA_V1, sizeof(IFN_INFER_BATCH_PROFILE_MMA_V1) - 1};
    IFN_INFER_INIT(ifn_serving_batch_extension);
    ifn_serving_batch_extension.id = IFN_INFER_EXT_BATCH_REQUEST;
    ifn_serving_batch_extension.version = 1;
    ifn_serving_batch_extension.payload = &ifn_serving_batch_profile;
    ifn_serving_batch_extension.payload_bytes = sizeof ifn_serving_batch_profile;
}
#endif
