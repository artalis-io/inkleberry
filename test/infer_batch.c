/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real provider ownership/streaming with CPU native doubles, not GPU numerics. */
#include "formal_infer_fixture.h"
extern atomic_uint ifn_infer_mock_batch_prepare_fail, ifn_infer_mock_batch_run_fail,
    ifn_infer_mock_batch_close_fail, ifn_infer_mock_batch_prepares;
extern atomic_int ifn_infer_mock_pause, ifn_infer_mock_arrived, ifn_infer_mock_resume;
static const ifn_infer_batch_api_v1 *ifn_batch_api;
static const ifn_infer_batch_refill_api_v1 *ifn_batch_refill;
static const ifn_infer_batch_prefill_api_v1 *ifn_batch_prefill;
extern atomic_uint ifn_infer_mock_batch_admit_fail, ifn_infer_mock_batch_admits;
static ifn_infer_batch *ifn_batch_current;

static ifn_infer_session *ifn_batch_session_profile(ifn_infer_model *m, const char *profile) {
    ifn_infer_session_config_v1 c;
    IFN_INFER_INIT(c);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_SESSION, &c, NULL));
    c.execution_profile = ifn_infer_text(profile);
    ifn_infer_session *s = NULL;
    assert(!ifn_handle_api->session_create(m, &c, &s, NULL));
    assert(!ifn_handle_api->session_prepare(s, NULL));
    return s;
}

static ifn_infer_session *ifn_batch_session(ifn_infer_model *m) {
    return ifn_batch_session_profile(m, IFN_INFER_BATCH_PROFILE_MMA_V1);
}

static ifn_status ifn_batch_request_limit(ifn_infer_session *s, ifn_infer_request **out,
                                          uint32_t output_kind, ifn_infer_bytes stop,
                                          uint64_t limit) {
    ifn_infer_request_config_v1 c;
    ifn_infer_input_v1 in;
    ifn_infer_batch_request_v1 profile;
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(c);
    IFN_INFER_INIT(in);
    IFN_INFER_INIT(profile);
    IFN_INFER_INIT(ext);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    profile.execution_profile = ifn_infer_text(s->profile);
    ext.id = IFN_INFER_EXT_BATCH_REQUEST;
    ext.version = 1;
    ext.payload = &profile;
    ext.payload_bytes = sizeof profile;
    c.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    c.output_kind = output_kind;
    c.max_output_tokens = limit;
    int32_t tokens[] = {65, 66};
    if (output_kind == IFN_OUTPUT_TEXT) {
        in.kind = IFN_INPUT_RAW_TEXT;
        in.text = ifn_infer_text("A");
        if (stop.bytes)
            c.stops = (ifn_infer_array){&stop, 1, sizeof stop, 0};
    } else {
        in.kind = IFN_INPUT_TOKENS;
        in.tokens = tokens;
        in.token_count = 2;
    }
    return ifn_handle_api->request_create(s, &in, &c, out, NULL);
}

static ifn_status ifn_batch_request(ifn_infer_session *s, ifn_infer_request **out,
                                    uint32_t output_kind, ifn_infer_bytes stop) {
    return ifn_batch_request_limit(s, out, output_kind, stop, 8);
}

typedef struct {
    ifn_infer_request *request;
    unsigned events, action;
    size_t bytes;
} ifn_batch_observer;

static uint32_t ifn_batch_event(void *context, const ifn_infer_event_v1 *event) {
    ifn_batch_observer *o = context;
    assert(event->sequence == o->events++);
    o->bytes += (size_t)event->text.bytes;
    ifn_infer_request *copy = o->request;
    assert(ifn_handle_api->request_close(&copy, NULL) == IFN_BUSY && copy == o->request);
    ifn_infer_batch *batch = ifn_batch_current;
    assert(ifn_batch_api->close(&batch, NULL) == IFN_BUSY && batch == ifn_batch_current);
    if (ifn_batch_refill) {
        ifn_infer_batch_ticket_v1 tickets[2] = {{0}};
        ifn_infer_batch_member_v1 member;
        IFN_INFER_INIT(member);
        member.request = o->request;
        member.emit = ifn_batch_event;
        assert(ifn_batch_refill->begin(batch, tickets, 2, NULL) == IFN_BUSY);
        assert(ifn_batch_refill->step(batch, NULL) == IFN_BUSY);
        assert(ifn_batch_refill->admit(batch, 0, &member, tickets, NULL) == IFN_BUSY);
        assert(ifn_batch_refill->retire(batch, tickets[0], NULL) == IFN_INVALID_ARGUMENT);
        tickets[0].generation = 1;
        assert(ifn_batch_refill->retire(batch, tickets[0], NULL) == IFN_BUSY);
    }
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    assert(!ifn_handle_api->request_progress(o->request, &progress, NULL));
    assert(progress.state == IFN_REQUEST_RUNNING);
    return o->action && o->events == 2 ? o->action : IFN_CALLBACK_CONTINUE;
}

static ifn_infer_batch *ifn_batch_create_pair(ifn_infer_session *s, ifn_infer_request **r,
                                              ifn_batch_observer *observers) {
    ifn_infer_batch_config_v1 c;
    IFN_INFER_INIT(c);
    assert(!ifn_batch_api->defaults(&c, NULL));
    ifn_infer_batch_member_v1 members[2];
    for (unsigned i = 0; i < 2; i++) {
        IFN_INFER_INIT(members[i]);
        members[i].request = r[i];
        if (observers) {
            observers[i].request = r[i];
            members[i].emit = ifn_batch_event;
            members[i].context = &observers[i];
        }
    }
    ifn_infer_batch *b = NULL;
    assert(!ifn_batch_api->create(s, &c, (ifn_infer_array){members, 2, sizeof members[0], 0}, &b,
                                  NULL));
    memset(members, 0xa5, sizeof members); /* bindings must have been copied */
    return b;
}

static void ifn_batch_finish(ifn_infer_model **m, ifn_infer_session **s, ifn_infer_request **r,
                             ifn_infer_batch **b) {
    assert(!ifn_batch_api->close(b, NULL) && !*b);
    for (unsigned i = 0; i < 2; i++)
        assert(!ifn_handle_api->request_close(&r[i], NULL));
    assert(!ifn_handle_api->session_close(s, NULL));
    assert(!ifn_handle_api->model_close(m, NULL));
}

static void ifn_batch_isolation_and_cleanup(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_batch_session(m);
    ifn_infer_request *r[2];
    for (unsigned i = 0; i < 2; i++)
        assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0}));
    ifn_batch_observer o[2] = {{0}};
    o[0].action = IFN_CALLBACK_CANCEL;
    ifn_infer_batch *b = ifn_batch_create_pair(s, r, o);
    ifn_batch_current = b;
    ifn_infer_batch_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    assert(!ifn_batch_api->plan(b, &plan, NULL));
    assert(plan.additional_owned_device_bytes == 4096 && plan.combined_owned_device_bytes == 5120);
    assert(plan.combined_owned_host_bytes >= plan.additional_owned_host_bytes);
    assert(plan.unknown_fields & IFN_INFER_MEMORY_UNKNOWN_VENDOR);
    assert(ifn_handle_api->request_run(r[0], ifn_batch_event, &o[0], NULL) == IFN_BUSY);
    assert(ifn_handle_api->request_close(&r[0], NULL) == IFN_BUSY);
    assert(ifn_handle_api->session_clear_cache(s, NULL) == IFN_BUSY);
    assert(ifn_handle_api->session_close(&s, NULL) == IFN_BUSY);
    assert(!ifn_batch_api->prepare(b, NULL));
    assert(!ifn_batch_api->plan(b, &plan, NULL));
    assert(plan.combined_owned_host_bytes ==
           sizeof(ifn_infer_mini_model) + atomic_load(&m->budget.live));
    assert(!ifn_batch_api->run(b, NULL));
    ifn_infer_result_v1 before[2], after[2];
    for (unsigned i = 0; i < 2; i++) {
        IFN_INFER_INIT(before[i]);
        assert(!ifn_handle_api->request_result(r[i], &before[i], NULL));
        assert(
            ifn_infer_equal(before[i].resolved_execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1));
    }
    assert(before[0].status == IFN_CANCELLED && before[0].generated_tokens == 2);
    assert(before[1].status == IFN_OK && before[1].generated_tokens == 8);
    assert(ifn_batch_api->run(b, NULL) == IFN_INFER_INVALID_STATE);
    atomic_store(&ifn_infer_mock_batch_close_fail, 1);
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    assert(ifn_batch_api->close(&b, &error) == IFN_GPU_ERROR && b);
    assert(error.flags & IFN_INFER_ERR_CLEANUP_PENDING);
    for (unsigned i = 0; i < 2; i++) {
        IFN_INFER_INIT(after[i]);
        assert(!ifn_handle_api->request_result(r[i], &after[i], NULL));
        assert(!memcmp(&before[i], &after[i], sizeof before[i]));
        assert(ifn_handle_api->request_close(&r[i], NULL) == IFN_BUSY);
    }
    atomic_store(&ifn_infer_mock_batch_close_fail, 0);
    ifn_batch_finish(&m, &s, r, &b);
}

typedef struct {
    ifn_infer_batch *batch;
    ifn_status status;
} ifn_batch_thread;

static void *ifn_batch_run_thread(void *context) {
    ifn_batch_thread *t = context;
    t->status = ifn_batch_api->run(t->batch, NULL);
    return NULL;
}

static void ifn_batch_cancel_races(void) {
    for (int pause = 1; pause <= 2; pause++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2];
        for (unsigned i = 0; i < 2; i++)
            assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
        ifn_infer_batch *b = ifn_batch_create_pair(s, r, NULL);
        assert(!ifn_batch_api->prepare(b, NULL));
        atomic_store(&ifn_infer_mock_pause, pause);
        atomic_store(&ifn_infer_mock_arrived, 0);
        atomic_store(&ifn_infer_mock_resume, 0);
        ifn_batch_thread t = {b, IFN_BUSY};
        ifn_test_thread thread;
        assert(!ifn_test_thread_create(&thread, NULL, ifn_batch_run_thread, &t));
        while (!atomic_load(&ifn_infer_mock_arrived))
            ifn_test_yield();
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(ifn_handle_api->request_result(r[0], &result, NULL) == IFN_INFER_NOT_READY);
        uint32_t disposition;
        assert(!ifn_handle_api->request_cancel(r[0], &disposition, NULL) &&
               disposition == IFN_CANCEL_ACCEPTED);
        assert(ifn_batch_api->close(&b, NULL) == IFN_BUSY && b);
        atomic_store(&ifn_infer_mock_resume, 1);
        assert(!ifn_test_thread_join(thread, NULL));
        atomic_store(&ifn_infer_mock_pause, 0);
        assert(t.status == IFN_OK);
        assert(!ifn_handle_api->request_result(r[0], &result, NULL) &&
               result.status == IFN_CANCELLED);
        assert(!ifn_handle_api->request_result(r[1], &result, NULL) && result.status == IFN_OK);
        assert(!ifn_handle_api->request_cancel(r[0], &disposition, NULL) &&
               disposition == IFN_CANCEL_TOO_LATE);
        ifn_batch_finish(&m, &s, r, &b);
    }
}

static void ifn_batch_rejections_and_faults(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_batch_session(m);
    ifn_infer_request *r[2];
    for (unsigned i = 0; i < 2; i++)
        assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
    assert(ifn_handle_api->request_run(r[0], NULL, NULL, NULL) == IFN_UNSUPPORTED);
    ifn_infer_batch_config_v1 c;
    IFN_INFER_INIT(c);
    assert(!ifn_batch_api->defaults(&c, NULL));
    ifn_infer_batch_member_v1 members[2];
    for (unsigned i = 0; i < 2; i++) {
        IFN_INFER_INIT(members[i]);
        members[i].request = r[i];
    }
    ifn_infer_array array = {members, 2, sizeof members[0], 0};
    ifn_infer_batch *b = NULL;
    uint64_t host_limit = c.max_additional_owned_host_bytes;
    c.max_additional_owned_host_bytes = 1;
    assert(ifn_batch_api->create(s, &c, array, &b, NULL) == IFN_LIMIT && !b && !r[0]->batch);
    c.max_additional_owned_host_bytes = host_limit;
    members[1].request = r[0];
    assert(ifn_batch_api->create(s, &c, array, &b, NULL) == IFN_INVALID_ARGUMENT && !b);
    members[1].request = r[1];
    members[1].reserved = 1;
    assert(ifn_batch_api->create(s, &c, array, &b, NULL) == IFN_INVALID_ARGUMENT && !b);
    members[1].reserved = 0;
    uint64_t limit = s->budget.limit;
    s->budget.limit = atomic_load(&s->budget.live);
    assert(ifn_batch_api->create(s, &c, array, &b, NULL) == IFN_OUT_OF_MEMORY && !b &&
           !r[0]->batch);
    s->budget.limit = limit;
    b = ifn_batch_create_pair(s, r, NULL);
    atomic_store(&ifn_infer_mock_batch_prepare_fail, 1);
    assert(ifn_batch_api->prepare(b, NULL) == IFN_GPU_ERROR);
    atomic_store(&ifn_infer_mock_batch_prepare_fail, 0);
    ifn_batch_finish(&m, &s, r, &b);
    m = ifn_handle_model();
    s = ifn_batch_session(m);
    for (unsigned i = 0; i < 2; i++)
        assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
    b = ifn_batch_create_pair(s, r, NULL);
    assert(!ifn_batch_api->prepare(b, NULL));
    atomic_store(&ifn_infer_mock_batch_run_fail, 1);
    assert(ifn_batch_api->run(b, NULL) == IFN_GPU_ERROR);
    atomic_store(&ifn_infer_mock_batch_run_fail, 0);
    for (unsigned i = 0; i < 2; i++) {
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(!ifn_handle_api->request_result(r[i], &result, NULL) &&
               result.status == IFN_GPU_ERROR);
    }
    ifn_batch_finish(&m, &s, r, &b);
}

static void ifn_batch_profile_admission(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_batch_session(m);
    ifn_infer_request_config_v1 c;
    ifn_infer_input_v1 in;
    ifn_infer_batch_request_v1 profile;
    ifn_infer_extension_v1 ext[2];
    IFN_INFER_INIT(c);
    IFN_INFER_INIT(in);
    IFN_INFER_INIT(profile);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    c.output_kind = IFN_OUTPUT_DISCARD;
    int32_t tokens[] = {65, 66};
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = tokens;
    in.token_count = 2;
    ifn_infer_request *r = NULL;
    assert(ifn_handle_api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    profile.execution_profile = ifn_infer_text(IFN_INFER_BATCH_PROFILE_MMA_V1);
    IFN_INFER_INIT(ext[0]);
    ext[0].id = IFN_INFER_EXT_BATCH_REQUEST;
    ext[0].version = 1;
    ext[0].payload = &profile;
    ext[0].payload_bytes = sizeof profile;
    c.extensions = (ifn_infer_array){ext, 1, sizeof ext[0], 0};
    for (unsigned mode = 0; mode < 6; mode++) {
        c.temperature = mode == 0 ? 0.1f : 0.0f;
        c.cache_scope = mode == 1 ? ifn_infer_text("tenant") : (ifn_infer_bytes){0};
        c.required_features = mode == 2 ? IFN_INFER_CAP_PREFIX_CACHE : 0;
        ext[0].version = mode == 3 ? 2 : 1;
        profile.execution_profile =
            ifn_infer_text(mode == 4 ? "legacy" : IFN_INFER_BATCH_PROFILE_MMA_V1);
        c.extensions.count = mode == 5 ? 2 : 1;
        ext[1] = ext[0];
        assert(ifn_handle_api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    }
    c.extensions.count = 1;
    assert(!ifn_handle_api->request_create(s, &in, &c, &r, NULL));
    ifn_infer_batch_config_v1 config;
    IFN_INFER_INIT(config);
    assert(!ifn_batch_api->defaults(&config, NULL));
    ifn_infer_batch_member_v1 member;
    IFN_INFER_INIT(member);
    member.request = r;
    /* Misaligned extended records: zero tails admitted, nonzero tails rejected. */
    unsigned char storage[sizeof member + 9];
    memset(storage, 0, sizeof storage);
    member.hdr.struct_size = sizeof member + 8;
    memcpy(storage + 1, &member, sizeof member);
    ifn_infer_array array = {storage + 1, 1, sizeof member + 8, 0};
    ifn_infer_batch *b = NULL;
    storage[sizeof storage - 1] = 1;
    assert(ifn_batch_api->create(s, &config, array, &b, NULL) == IFN_UNSUPPORTED && !b &&
           !r->batch);
    storage[sizeof storage - 1] = 0;
    uint64_t device_budget = s->device_budget;
    s->device_budget = 4096;
    assert(ifn_batch_api->create(s, &config, array, &b, NULL) == IFN_LIMIT && !b && !r->batch);
    s->device_budget = device_budget;
    assert(!ifn_batch_api->create(s, &config, array, &b, NULL));
    ifn_infer_batch_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    plan.hdr.struct_size--;
    assert(ifn_batch_api->plan(b, &plan, NULL) == IFN_INVALID_ARGUMENT);
    assert(!ifn_batch_api->close(&b, NULL));
    assert(!ifn_handle_api->request_close(&r, NULL));
    assert(!ifn_handle_api->session_close(&s, NULL));
    s = ifn_handle_session(m, true);
    assert(ifn_handle_api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    assert(!ifn_handle_api->session_close(&s, NULL));
    assert(!ifn_handle_api->model_close(&m, NULL));
}

static void ifn_batch_text_stop(const char *tokenizer) {
    ifn_infer_model *m = ifn_handle_model();
    assert(!ifn_tokenizer_open(tokenizer, &m->allocator, &ifn_infer_mini_owner(m)->tokenizer));
    ifn_infer_session *s = ifn_batch_session(m);
    ifn_infer_request *r[2];
    assert(!ifn_batch_request(s, &r[0], IFN_OUTPUT_TEXT, ifn_infer_text("AB")));
    assert(!ifn_batch_request(s, &r[1], IFN_OUTPUT_TEXT, (ifn_infer_bytes){0}));
    ifn_batch_observer o[2] = {{0}};
    ifn_infer_batch *b = ifn_batch_create_pair(s, r, o);
    ifn_batch_current = b;
    assert(!ifn_batch_api->prepare(b, NULL));
    assert(!ifn_batch_api->run(b, NULL));
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    assert(!ifn_handle_api->request_result(r[0], &result, NULL));
    assert(result.finish_reason == IFN_FINISH_STOP_STRING_V1 && result.generated_tokens == 2 &&
           result.content_bytes == 0);
    assert(!ifn_handle_api->request_result(r[1], &result, NULL) && result.generated_tokens == 8 &&
           result.content_bytes == 8);
    ifn_batch_finish(&m, &s, r, &b);
}

static const ifn_infer_batch_lifecycle_api_v1 *ifn_batch_lifecycle;
extern atomic_uint ifn_infer_mock_batch_retire_fail, ifn_infer_mock_batch_result_fail;

static void ifn_batch_incremental_drain(ifn_infer_batch *b) {
    for (unsigned tick = 0; tick < 16; tick++) {
        ifn_infer_batch_info_v1 info;
        IFN_INFER_INIT(info);
        assert(!ifn_batch_api->info(b, &info, NULL));
        if (info.state == IFN_BATCH_TERMINAL)
            return;
        assert(!ifn_batch_lifecycle->step(b, NULL));
    }
    assert(!"incremental batch failed to finish");
}

static void ifn_batch_incremental_isolation(void) {
    for (unsigned iteration = 0; iteration < 16; iteration++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2];
        for (unsigned i = 0; i < 2; i++)
            assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0}));
        ifn_batch_observer o[2] = {{0}};
        o[0].action = IFN_CALLBACK_STOP;
        ifn_infer_batch *b = ifn_batch_create_pair(s, r, o);
        ifn_batch_current = b;
        assert(ifn_batch_lifecycle->begin(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_lifecycle->step(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_lifecycle->retire(b, 0, NULL) == IFN_INFER_INVALID_STATE);
        assert(!ifn_batch_api->prepare(b, NULL));
        assert(!ifn_batch_lifecycle->begin(b, NULL));
        assert(ifn_batch_api->run(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_lifecycle->begin(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_lifecycle->retire(b, UINT32_MAX, NULL) == IFN_INVALID_ARGUMENT);
        assert(ifn_batch_lifecycle->retire(b, 0, NULL) == IFN_INFER_NOT_READY);
        assert(!ifn_batch_lifecycle->step(b, NULL));
        ifn_infer_result_v1 result, before;
        IFN_INFER_INIT(result);
        IFN_INFER_INIT(before);
        assert(!ifn_handle_api->request_result(r[0], &before, NULL));
        assert(before.status == IFN_OK && before.generated_tokens == 2 &&
               before.finish_reason == IFN_FINISH_CALLBACK_V1);
        assert(ifn_handle_api->request_result(r[1], &result, NULL) == IFN_INFER_NOT_READY);
        assert(ifn_handle_api->request_close(&r[0], NULL) == IFN_BUSY);
        assert(!ifn_batch_lifecycle->retire(b, 0, NULL));
        assert(ifn_batch_lifecycle->retire(b, 0, NULL) == IFN_INFER_INVALID_STATE);
        assert(!ifn_handle_api->request_result(r[0], &result, NULL));
        assert(!memcmp(&before, &result, sizeof result));
        uint32_t disposition;
        assert(!ifn_handle_api->request_cancel(r[0], &disposition, NULL) &&
               disposition == IFN_CANCEL_TOO_LATE);
        /* Free the early member before continuing. ASan must catch any retained
         * native controls, publication records or copied member binding use. */
        assert(!ifn_handle_api->request_close(&r[0], NULL) && !r[0]);
        memset(&o[0], 0xa5, sizeof o[0]);
        ifn_batch_incremental_drain(b);
        assert(!ifn_handle_api->request_result(r[1], &result, NULL));
        assert(result.status == IFN_OK && result.generated_tokens == 8 && o[1].events == 8);
        assert(!ifn_batch_lifecycle->retire(b, 1, NULL));
        assert(!ifn_handle_api->request_close(&r[1], NULL));
        assert(ifn_batch_lifecycle->step(b, NULL) == IFN_INFER_INVALID_STATE);
        if (!iteration) {
            /* Both requests are already freed: retained owner cleanup must not
             * dereference former members, including on a failed-close retry. */
            atomic_store(&ifn_infer_mock_batch_close_fail, 1);
            assert(ifn_batch_api->close(&b, NULL) == IFN_GPU_ERROR && b);
            assert(ifn_handle_api->session_close(&s, NULL) == IFN_BUSY && s);
            atomic_store(&ifn_infer_mock_batch_close_fail, 0);
        }
        ifn_batch_finish(&m, &s, r, &b);
    }
}

static void *ifn_batch_incremental_thread(void *context) {
    ifn_batch_thread *t = context;
    t->status = atomic_load(&ifn_infer_mock_pause) == 1 ? ifn_batch_lifecycle->begin(t->batch, NULL)
                                                        : ifn_batch_lifecycle->step(t->batch, NULL);
    return NULL;
}

static void ifn_batch_incremental_cancel_races(void) {
    for (int pause = 1; pause <= 2; pause++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2];
        for (unsigned i = 0; i < 2; i++)
            assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
        ifn_infer_batch *b = ifn_batch_create_pair(s, r, NULL);
        assert(!ifn_batch_api->prepare(b, NULL));
        if (pause == 2)
            assert(!ifn_batch_lifecycle->begin(b, NULL));
        atomic_store(&ifn_infer_mock_pause, pause);
        atomic_store(&ifn_infer_mock_arrived, 0);
        atomic_store(&ifn_infer_mock_resume, 0);
        ifn_batch_thread t = {b, IFN_BUSY};
        ifn_test_thread thread;
        assert(!ifn_test_thread_create(&thread, NULL, ifn_batch_incremental_thread, &t));
        while (!atomic_load(&ifn_infer_mock_arrived))
            ifn_test_yield();
        uint32_t disposition;
        assert(!ifn_handle_api->request_cancel(r[0], &disposition, NULL) &&
               disposition == IFN_CANCEL_ACCEPTED);
        assert(ifn_batch_api->close(&b, NULL) == IFN_BUSY);
        assert(ifn_batch_lifecycle->retire(b, 0, NULL) == IFN_BUSY);
        assert(ifn_handle_api->request_close(&r[0], NULL) == IFN_BUSY);
        atomic_store(&ifn_infer_mock_resume, 1);
        assert(!ifn_test_thread_join(thread, NULL) && t.status == IFN_OK);
        atomic_store(&ifn_infer_mock_pause, 0);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(!ifn_handle_api->request_result(r[0], &result, NULL) &&
               result.status == IFN_CANCELLED);
        assert(!ifn_batch_lifecycle->retire(b, 0, NULL));
        assert(!ifn_handle_api->request_close(&r[0], NULL));
        ifn_batch_incremental_drain(b);
        assert(!ifn_handle_api->request_result(r[1], &result, NULL) && result.status == IFN_OK);
        ifn_batch_finish(&m, &s, r, &b);
    }
}

static void ifn_batch_incremental_failures(void) {
    /* Later peer failure, failed detach, and unexpected result lookup failure all
     * retain every still-attached member; they never rewrite a published result. */
    for (unsigned fault = 0; fault < 3; fault++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2];
        for (unsigned i = 0; i < 2; i++)
            assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0}));
        ifn_batch_observer o[2] = {{0}};
        o[0].action = IFN_CALLBACK_STOP;
        ifn_infer_batch *b = ifn_batch_create_pair(s, r, o);
        ifn_batch_current = b;
        assert(!ifn_batch_api->prepare(b, NULL));
        assert(!ifn_batch_lifecycle->begin(b, NULL));
        assert(!ifn_batch_lifecycle->step(b, NULL));
        ifn_infer_result_v1 before, after;
        IFN_INFER_INIT(before);
        IFN_INFER_INIT(after);
        assert(!ifn_handle_api->request_result(r[0], &before, NULL));
        if (fault == 1) {
            atomic_store(&ifn_infer_mock_batch_retire_fail, 1);
            assert(ifn_batch_lifecycle->retire(b, 0, NULL) == IFN_GPU_ERROR);
            atomic_store(&ifn_infer_mock_batch_retire_fail, 0);
        } else {
            atomic_uint *flag =
                fault ? &ifn_infer_mock_batch_result_fail : &ifn_infer_mock_batch_run_fail;
            atomic_store(flag, 1);
            assert(ifn_batch_lifecycle->step(b, NULL) == IFN_GPU_ERROR);
            atomic_store(flag, 0);
        }
        assert(ifn_handle_api->request_close(&r[0], NULL) == IFN_BUSY);
        assert(!ifn_handle_api->request_result(r[0], &after, NULL));
        assert(!memcmp(&before, &after, sizeof before));
        assert(ifn_batch_lifecycle->step(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_lifecycle->retire(b, 0, NULL) == IFN_INFER_INVALID_STATE);
        atomic_store(&ifn_infer_mock_batch_close_fail, 1);
        assert(ifn_batch_api->close(&b, NULL) == IFN_GPU_ERROR && b);
        assert(ifn_handle_api->request_close(&r[1], NULL) == IFN_BUSY);
        atomic_store(&ifn_infer_mock_batch_close_fail, 0);
        assert(!ifn_batch_api->close(&b, NULL));
        assert(!ifn_handle_api->request_result(r[0], &after, NULL));
        assert(!memcmp(&before, &after, sizeof before));
        assert(!ifn_handle_api->request_result(r[1], &after, NULL));
        assert(after.status == (ifn_status)(fault == 1 ? IFN_CANCELLED : IFN_GPU_ERROR));
        ifn_batch_finish(&m, &s, r, &b);
    }
    /* Closing a healthy partially executed child drains and cancels remaining
     * members; callers can then close requests without driving more ticks. */
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_batch_session(m);
    ifn_infer_request *r[2];
    for (unsigned i = 0; i < 2; i++)
        assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
    ifn_infer_batch *b = ifn_batch_create_pair(s, r, NULL);
    assert(!ifn_batch_api->prepare(b, NULL));
    assert(!ifn_batch_lifecycle->begin(b, NULL));
    assert(!ifn_batch_api->close(&b, NULL));
    for (unsigned i = 0; i < 2; i++) {
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(!ifn_handle_api->request_result(r[i], &result, NULL));
        assert(result.status == IFN_CANCELLED && result.generated_tokens == 1);
    }
    ifn_batch_finish(&m, &s, r, &b);
}

static void ifn_batch_refill_drain(ifn_infer_batch *b) {
    for (unsigned tick = 0; tick < 2048; tick++) {
        ifn_infer_batch_info_v1 info;
        IFN_INFER_INIT(info);
        assert(!ifn_batch_api->info(b, &info, NULL));
        if (info.state == IFN_BATCH_TERMINAL)
            return;
        assert(!ifn_batch_refill->step(b, NULL));
    }
    assert(!"refill failed to drain");
}

static void ifn_batch_refill_isolation(void) {
    for (unsigned slot = 0; slot < 2; slot++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2] = {NULL, NULL};
        for (unsigned i = 0; i < 2; i++)
            assert(!ifn_batch_request_limit(s, &r[i], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0},
                                            i == slot ? 2 : 1024));
        ifn_batch_observer o[2] = {{0}};
        ifn_infer_batch *b = ifn_batch_create_pair(s, r, o);
        ifn_batch_current = b;
        ifn_infer_batch_ticket_v1 tickets[2] = {{99, 99, 0}, {99, 99, 0}};
        assert(ifn_batch_refill->begin(b, tickets, 2, NULL) == IFN_INFER_INVALID_STATE);
        assert(!tickets[0].generation && !tickets[1].generation);
        assert(!ifn_batch_api->prepare(b, NULL));
        assert(ifn_batch_refill->begin(b, tickets, 1, NULL) == IFN_INVALID_ARGUMENT);
        assert(!ifn_batch_refill->begin(b, tickets, 2, NULL));
        assert(tickets[0].generation == 1 && tickets[0].slot == 0 && !tickets[0].reserved);
        assert(tickets[1].generation == 1 && tickets[1].slot == 1 && !tickets[1].reserved);
        assert(ifn_batch_lifecycle->step(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_lifecycle->retire(b, slot, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_api->run(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_refill->retire(b, tickets[slot], NULL) == IFN_INFER_NOT_READY);
        assert(!ifn_batch_refill->step(b, NULL));
        assert(!ifn_batch_refill->retire(b, tickets[slot], NULL));
        assert(!ifn_handle_api->request_close(&r[slot], NULL));
        ifn_infer_batch_ticket_v1 previous = tickets[slot];
        uint64_t live = atomic_load(&m->budget.live);
        for (unsigned round = 0; round < 100; round++) {
            assert(!ifn_batch_request(s, &r[slot], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0}));
            o[slot] = (ifn_batch_observer){r[slot], 0,
                                           round % 2 ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_STOP, 0};
            ifn_infer_batch_member_v1 member;
            IFN_INFER_INIT(member);
            member.request = r[slot];
            member.emit = ifn_batch_event;
            member.context = &o[slot];
            unsigned before = o[1 - slot].events;
            assert(!ifn_batch_refill->admit(b, slot, &member, &tickets[slot], NULL));
            assert(tickets[slot].generation == round + 2 && tickets[slot].slot == slot);
            assert(o[1 - slot].events == before);
            assert(ifn_batch_refill->retire(b, previous, NULL) == IFN_INFER_INVALID_STATE);
            ifn_infer_batch_ticket_v1 invalid = tickets[slot];
            invalid.reserved = 1;
            assert(ifn_batch_refill->retire(b, invalid, NULL) == IFN_INVALID_ARGUMENT);
            assert(ifn_handle_api->request_close(&r[slot], NULL) == IFN_BUSY);
            ifn_infer_batch_ticket_v1 rejected = {99, 99, 0};
            assert(ifn_batch_refill->admit(b, slot, &member, &rejected, NULL) == IFN_BUSY);
            assert(!rejected.generation && !rejected.slot && !rejected.reserved);
            assert(!ifn_batch_refill->step(b, NULL));
            ifn_infer_result_v1 result;
            IFN_INFER_INIT(result);
            assert(!ifn_handle_api->request_result(r[slot], &result, NULL));
            assert(result.generated_tokens == 2 &&
                   result.status == (uint32_t)(round % 2 ? IFN_CANCELLED : IFN_OK));
            assert(!ifn_batch_refill->retire(b, tickets[slot], NULL));
            previous = tickets[slot];
            assert(!ifn_handle_api->request_close(&r[slot], NULL));
            assert(atomic_load(&m->budget.live) == live);
            ifn_infer_batch_info_v1 info;
            IFN_INFER_INIT(info);
            assert(!ifn_batch_api->info(b, &info, NULL));
            assert(info.member_count == 1 && info.state == IFN_BATCH_RUNNING);
        }
        ifn_batch_refill_drain(b);
        assert(!ifn_batch_refill->retire(b, tickets[1 - slot], NULL));
        assert(!ifn_handle_api->request_close(&r[1 - slot], NULL));
        /* An empty TERMINAL owner may accept again; old native/private tickets
         * never stand in for the new public identity. */
        assert(!ifn_batch_request(s, &r[slot], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
        ifn_infer_batch_member_v1 member;
        IFN_INFER_INIT(member);
        member.request = r[slot];
        assert(!ifn_batch_refill->admit(b, slot, &member, &tickets[slot], NULL));
        assert(ifn_batch_refill->retire(b, previous, NULL) == IFN_INFER_INVALID_STATE);
        ifn_batch_refill_drain(b);
        assert(!ifn_batch_refill->retire(b, tickets[slot], NULL));
        assert(!ifn_handle_api->request_close(&r[slot], NULL));
        ifn_batch_finish(&m, &s, r, &b);
    }
}

typedef struct {
    ifn_infer_batch *batch;
    ifn_infer_batch_member_v1 member;
    ifn_infer_batch_ticket_v1 ticket;
    ifn_status status;
} ifn_batch_refill_thread;

static void *ifn_batch_refill_admit_thread(void *context) {
    ifn_batch_refill_thread *t = context;
    t->status = ifn_batch_refill->admit(t->batch, 1, &t->member, &t->ticket, NULL);
    return NULL;
}

static void ifn_batch_refill_rejection_and_race(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_batch_session(m);
    ifn_infer_request *r[2] = {NULL, NULL};
    assert(!ifn_batch_request(s, &r[0], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
    ifn_infer_batch_member_v1 member;
    IFN_INFER_INIT(member);
    member.request = r[0];
    ifn_infer_batch_config_v1 config;
    IFN_INFER_INIT(config);
    assert(!ifn_batch_api->defaults(&config, NULL));
    ifn_infer_batch *b = NULL;
    assert(!ifn_batch_api->create(s, &config, (ifn_infer_array){&member, 1, sizeof member, 0}, &b,
                                  NULL));
    assert(!ifn_batch_api->prepare(b, NULL));
    ifn_infer_batch_ticket_v1 original, ticket;
    assert(!ifn_batch_refill->begin(b, &original, 1, NULL));
    size_t calls = atomic_load(&ifn_infer_mock_batch_admits);
    assert(ifn_batch_refill->admit(b, 1, &member, &ticket, NULL) == IFN_BUSY);
    assert(!ticket.generation); /* already attached request is not a new occupant */
    assert(!ifn_batch_request(s, &r[1], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0}));
    member.request = r[1];
    assert(ifn_batch_refill->admit(b, 1, &member, &ticket, NULL) == IFN_INVALID_ARGUMENT);
    member.emit = ifn_batch_event;
    member.reserved = 1;
    assert(ifn_batch_refill->admit(b, 1, &member, &ticket, NULL) == IFN_INVALID_ARGUMENT);
    member.reserved = 0;
    member.hdr.flags = 1;
    assert(ifn_batch_refill->admit(b, 1, &member, &ticket, NULL) != IFN_OK);
    member.hdr.flags = 0;
    assert(ifn_batch_refill->admit(b, 2, &member, &ticket, NULL) == IFN_INVALID_ARGUMENT);
    r[1]->batch_profile = 0; /* explicit malformed prepared-state guard, CPU fixture only */
    assert(ifn_batch_refill->admit(b, 1, &member, &ticket, NULL) == IFN_UNSUPPORTED);
    r[1]->batch_profile = IFN_BATCH_PROFILE_MMA_V1;
    assert(atomic_load(&ifn_infer_mock_batch_admits) == calls);
    assert(!ticket.generation && atomic_load(&r[1]->phase) == IFN_REQUEST_PREPARED && !r[1]->batch);
    ifn_batch_observer observer = {r[1], 0, 0, 0};
    member.context = &observer;
    ifn_batch_current = b;
    ifn_batch_refill_thread t = {b, member, {0}, IFN_BUSY};
    atomic_store(&ifn_infer_mock_pause, 3);
    atomic_store(&ifn_infer_mock_arrived, 0);
    atomic_store(&ifn_infer_mock_resume, 0);
    ifn_test_thread thread;
    assert(!ifn_test_thread_create(&thread, NULL, ifn_batch_refill_admit_thread, &t));
    while (!atomic_load(&ifn_infer_mock_arrived))
        ifn_test_yield();
    uint32_t disposition;
    assert(!ifn_handle_api->request_cancel(r[1], &disposition, NULL));
    assert(disposition == IFN_CANCEL_ACCEPTED);
    assert(ifn_handle_api->request_close(&r[1], NULL) == IFN_BUSY);
    assert(ifn_batch_api->close(&b, NULL) == IFN_BUSY);
    atomic_store(&ifn_infer_mock_resume, 1);
    assert(!ifn_test_thread_join(thread, NULL) && t.status == IFN_OK);
    atomic_store(&ifn_infer_mock_pause, 0);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    assert(!ifn_handle_api->request_result(r[1], &result, NULL));
    assert(result.status == IFN_CANCELLED && result.generated_tokens == 0);
    assert(!ifn_batch_refill->retire(b, t.ticket, NULL));
    assert(!ifn_handle_api->request_close(&r[1], NULL));
    ifn_batch_finish(&m, &s, r, &b);
}

static void ifn_batch_refill_failures(void) {
    for (unsigned fault = 1; fault <= 4; fault++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2] = {NULL, NULL};
        assert(!ifn_batch_request_limit(s, &r[0], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}, 1));
        ifn_infer_batch_member_v1 member;
        IFN_INFER_INIT(member);
        member.request = r[0];
        ifn_infer_batch_config_v1 config;
        IFN_INFER_INIT(config);
        assert(!ifn_batch_api->defaults(&config, NULL));
        ifn_infer_batch *b = NULL;
        assert(!ifn_batch_api->create(s, &config, (ifn_infer_array){&member, 1, sizeof member, 0},
                                      &b, NULL));
        assert(!ifn_batch_api->prepare(b, NULL));
        ifn_infer_batch_ticket_v1 tickets[2] = {{0}};
        assert(!ifn_batch_refill->begin(b, tickets, 2, NULL));
        ifn_infer_result_v1 snapshot, result;
        IFN_INFER_INIT(snapshot);
        assert(!ifn_handle_api->request_result(r[0], &snapshot, NULL));
        assert(!ifn_batch_request(s, &r[1], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
        member.request = r[1];
        atomic_store(&ifn_infer_mock_batch_admit_fail, fault < 3 ? fault : 0);
        atomic_store(&ifn_infer_mock_batch_result_fail, fault == 3);
        ifn_status rc = ifn_batch_refill->admit(b, 1, &member, &tickets[1], NULL);
        if (fault == 4) {
            assert(rc == IFN_OK);
            ifn_batch_refill_drain(b);
            atomic_store(&ifn_infer_mock_batch_retire_fail, 1);
            rc = ifn_batch_refill->retire(b, tickets[1], NULL);
        }
        assert(rc == (uint32_t)(fault == 1 ? IFN_BUSY : IFN_GPU_ERROR));
        assert(tickets[1].generation == 1 && tickets[1].slot == 1);
        assert(ifn_handle_api->request_close(&r[1], NULL) == IFN_BUSY);
        IFN_INFER_INIT(result);
        assert(!ifn_handle_api->request_result(r[0], &result, NULL));
        assert(!memcmp(&snapshot, &result, sizeof result));
        assert(ifn_batch_refill->step(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_refill->retire(b, tickets[0], NULL) == IFN_INFER_INVALID_STATE);
        atomic_store(&ifn_infer_mock_batch_admit_fail, 0);
        atomic_store(&ifn_infer_mock_batch_result_fail, 0);
        atomic_store(&ifn_infer_mock_batch_retire_fail, 0);
        atomic_store(&ifn_infer_mock_batch_close_fail, 1);
        assert(ifn_batch_api->close(&b, NULL) == IFN_GPU_ERROR && b);
        assert(ifn_handle_api->request_close(&r[1], NULL) == IFN_BUSY);
        atomic_store(&ifn_infer_mock_batch_close_fail, 0);
        ifn_batch_finish(&m, &s, r, &b);
    }
}

static void ifn_batch_prefill_isolation(void) {
    for (unsigned failure = 0; failure < 4; failure++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_batch_session(m);
        ifn_infer_request *r[2] = {NULL, NULL};
        for (unsigned i = 0; i < 2; i++)
            assert(!ifn_batch_request(s, &r[i], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
        ifn_infer_batch *b = ifn_batch_create_pair(s, r, NULL);
        assert(!ifn_batch_api->prepare(b, NULL));
        ifn_infer_batch_ticket_v1 tickets[2] = {{0}};
        assert(!ifn_batch_prefill->begin(b, tickets, 2, NULL));
        assert(tickets[0].generation && tickets[1].generation);
        assert(ifn_batch_refill->step(b, NULL) == IFN_INFER_INVALID_STATE);
        assert(ifn_batch_refill->retire(b, tickets[0], NULL) == IFN_INFER_INVALID_STATE);
        uint32_t done = 99;
        ifn_infer_batch_ticket_v1 invalid = tickets[0];
        invalid.generation++;
        assert(ifn_batch_prefill->prefill(b, invalid, &done, NULL) == IFN_INFER_INVALID_STATE);
        assert(!done);
        for (unsigned i = 0; i < 2; i++) {
            ifn_infer_progress_v1 progress;
            IFN_INFER_INIT(progress);
            assert(!ifn_handle_api->request_progress(r[i], &progress, NULL));
            assert(!progress.generated_tokens && !progress.prompt_tokens_processed);
            assert(ifn_batch_prefill->retire(b, tickets[i], NULL) == IFN_INFER_NOT_READY);
            assert(!ifn_batch_prefill->prefill(b, tickets[i], &done, NULL) && !done);
        }
        if (failure == 2) {
            atomic_store(&ifn_infer_mock_batch_run_fail, 1);
            assert(ifn_batch_prefill->prefill(b, tickets[0], &done, NULL) == IFN_GPU_ERROR);
            assert(!done);
            atomic_store(&ifn_infer_mock_batch_run_fail, 0);
        } else {
            uint32_t disposition;
            assert(!ifn_handle_api->request_cancel(r[0], &disposition, NULL));
            assert(!ifn_batch_prefill->prefill(b, tickets[0], &done, NULL) && done);
            assert(ifn_batch_prefill->prefill(b, tickets[0], &done, NULL) ==
                   IFN_INFER_INVALID_STATE);
            assert(!done);
            assert(!ifn_batch_prefill->retire(b, tickets[0], NULL));
            assert(!ifn_handle_api->request_close(&r[0], NULL));
            assert(!ifn_batch_request(s, &r[0], IFN_OUTPUT_DISCARD, (ifn_infer_bytes){0}));
            ifn_infer_batch_member_v1 member;
            IFN_INFER_INIT(member);
            member.request = r[0];
            ifn_infer_batch_ticket_v1 old = tickets[0];
            if (failure == 3)
                atomic_store(&ifn_infer_mock_batch_admit_fail, 1);
            ifn_status admitted = ifn_batch_prefill->enqueue(b, 0, &member, &tickets[0], NULL);
            ifn_status expected = failure == 3 ? IFN_GPU_ERROR : IFN_OK;
            assert(admitted == expected);
            atomic_store(&ifn_infer_mock_batch_admit_fail, 0);
            assert(tickets[0].generation > old.generation);
            assert(ifn_batch_prefill->prefill(b, old, &done, NULL) == IFN_INFER_INVALID_STATE);
            if (!failure) {
                assert(!ifn_batch_prefill->prefill(b, tickets[1], &done, NULL) && done);
                assert(!ifn_batch_prefill->prefill(b, tickets[0], &done, NULL) && !done);
                assert(!ifn_batch_prefill->step(b, NULL));
                assert(!ifn_batch_prefill->prefill(b, tickets[0], &done, NULL) && done);
                for (unsigned tick = 0; tick < 8; tick++) {
                    ifn_infer_batch_info_v1 info;
                    IFN_INFER_INIT(info);
                    assert(!ifn_batch_api->info(b, &info, NULL));
                    if (info.state == IFN_BATCH_TERMINAL)
                        break;
                    assert(!ifn_batch_prefill->step(b, NULL));
                }
                for (unsigned i = 0; i < 2; i++) {
                    ifn_infer_result_v1 result;
                    IFN_INFER_INIT(result);
                    assert(!ifn_handle_api->request_result(r[i], &result, NULL));
                    assert(result.status == IFN_OK && result.generated_tokens == 8);
                    assert(!ifn_batch_prefill->retire(b, tickets[i], NULL));
                }
            }
        }
        atomic_store(&ifn_infer_mock_batch_close_fail, 1);
        assert(ifn_batch_api->close(&b, NULL) == IFN_GPU_ERROR && b);
        atomic_store(&ifn_infer_mock_batch_close_fail, 0);
        assert(!ifn_batch_api->close(&b, NULL));
        for (unsigned i = 0; i < 2; i++) {
            ifn_infer_result_v1 result;
            IFN_INFER_INIT(result);
            assert(!ifn_handle_api->request_result(r[i], &result, NULL));
            ifn_status expected = failure >= 2 ? IFN_GPU_ERROR : failure ? IFN_CANCELLED : IFN_OK;
            assert(result.status == expected);
        }
        ifn_batch_finish(&m, &s, r, &b);
    }
}

static void ifn_batch_mtp_rejections(ifn_infer_session *s) {
    for (unsigned mode = 0; mode < 10; mode++) {
        ifn_infer_request_config_v1 config;
        IFN_INFER_INIT(config);
        assert(!ifn_handle_api->defaults(IFN_DEFAULT_REQUEST, &config, NULL));
        config.output_kind = IFN_OUTPUT_DISCARD;
        config.max_output_tokens = 8;
        ifn_infer_batch_request_v1 profile;
        ifn_infer_inkling_request_v1 tuning;
        ifn_infer_extension_v1 ext[2];
        IFN_INFER_INIT(profile);
        IFN_INFER_INIT(tuning);
        IFN_INFER_INIT(ext[0]);
        IFN_INFER_INIT(ext[1]);
        profile.execution_profile = ifn_infer_text(mode == 1 ? IFN_INFER_BATCH_PROFILE_MMA_V1
                                                             : IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1);
        ext[0].id = IFN_INFER_EXT_BATCH_REQUEST;
        ext[0].version = 1;
        ext[0].payload = &profile;
        ext[0].payload_bytes = sizeof profile;
        ext[1].id = IFN_INFER_EXT_INKLING_REQUEST;
        ext[1].version = 1;
        ext[1].payload = &tuning;
        ext[1].payload_bytes = sizeof tuning;
        config.extensions = mode ? (ifn_infer_array){ext, 1, sizeof *ext, 0} : (ifn_infer_array){0};
        if (mode == 2)
            config.temperature = .5f;
        if (mode == 3)
            config.cache_scope = ifn_infer_text("scope");
        if (mode == 4 || mode == 5 || mode >= 8) {
            tuning.draft_tokens = mode >= 8 ? 1 : mode == 5 ? 2 : 0;
            config.extensions.count = 2;
        }
        if (mode == 6)
            config.required_features = IFN_INFER_CAP_PREFIX_CACHE;
        if (mode == 7)
            config.required_features = IFN_INFER_CAP_SPECULATION;
        if (mode == 8) {
            ifn_infer_extension_v1 swap = ext[0];
            ext[0] = ext[1];
            ext[1] = swap;
        }
        ifn_infer_input_v1 input;
        IFN_INFER_INIT(input);
        int32_t token = 65;
        input.kind = IFN_INPUT_TOKENS;
        input.tokens = &token;
        input.token_count = 1;
        ifn_infer_request *request = (void *)1;
        ifn_status status = ifn_handle_api->request_create(s, &input, &config, &request, NULL);
        if (mode < 7)
            assert(status == IFN_UNSUPPORTED && !request);
        else {
            assert(status == IFN_OK && request &&
                   ifn_infer_inkling_input(request)->decode.draft_tokens == 1);
            assert(!ifn_handle_api->request_close(&request, NULL));
        }
    }
}

static void ifn_batch_mtp_profile(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_mini_owner(m)->weights_config.mode = 2;
    ifn_infer_session_config_v1 config;
    IFN_INFER_INIT(config);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_SESSION, &config, NULL));
    config.execution_profile = ifn_infer_text(IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1);
    ifn_infer_session *s = NULL;
    assert(ifn_handle_api->session_create(m, &config, &s, NULL) == IFN_UNSUPPORTED && !s);
    ifn_infer_mini_owner(m)->weights_config.with_mtp = 1;
    s = ifn_batch_session_profile(m, IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1);
    ifn_batch_mtp_rejections(s);
    ifn_infer_batch_capabilities_v1 cap;
    IFN_INFER_INIT(cap);
    assert(!ifn_batch_api->capabilities(s, &cap, NULL));
    assert(ifn_infer_equal(cap.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1));
    ifn_infer_request *requests[2] = {NULL, NULL};
    for (unsigned i = 0; i < 2; i++) {
        assert(!ifn_batch_request(s, &requests[i], IFN_OUTPUT_RAW_TOKENS, (ifn_infer_bytes){0}));
        assert(requests[i]->batch_profile == IFN_BATCH_PROFILE_MMA_MTP1_V1 &&
               ifn_infer_inkling_input(requests[i])->decode.draft_tokens == 1);
    }
    ifn_infer_batch_member_v1 members[2];
    ifn_batch_observer observers[2] = {{0}};
    for (unsigned i = 0; i < 2; i++) {
        IFN_INFER_INIT(members[i]);
        observers[i].request = requests[i];
        members[i].request = requests[i];
        members[i].emit = ifn_batch_event;
        members[i].context = &observers[i];
    }
    ifn_infer_batch_config_v1 batch_config;
    IFN_INFER_INIT(batch_config);
    assert(!ifn_batch_api->defaults(&batch_config, NULL));
    ifn_infer_batch *b = NULL;
    assert(!ifn_batch_api->create(s, &batch_config,
                                  (ifn_infer_array){members, 2, sizeof *members, 0}, &b, NULL));
    ifn_batch_current = b;
    assert(!ifn_batch_api->prepare(b, NULL));
    ifn_infer_batch_ticket_v1 tickets[2] = {{0}};
    assert(ifn_batch_refill->begin(b, tickets, 2, NULL) == IFN_UNSUPPORTED);
    assert(ifn_batch_prefill->begin(b, tickets, 2, NULL) == IFN_UNSUPPORTED);
    assert(!ifn_batch_api->run(b, NULL));
    for (unsigned i = 0; i < 2; i++) {
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(!ifn_handle_api->request_result(requests[i], &result, NULL));
        assert(result.status == IFN_OK && result.generated_tokens == 8);
        ifn_infer_request *copy = requests[i];
        assert(ifn_handle_api->request_close(&copy, NULL) == IFN_BUSY && copy == requests[i]);
    }
    assert(!ifn_batch_api->close(&b, NULL));
    for (unsigned i = 0; i < 2; i++)
        assert(!ifn_handle_api->request_close(&requests[i], NULL));
    assert(!ifn_handle_api->session_close(&s, NULL));
    assert(!ifn_handle_api->model_close(&m, NULL));
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--refill-guards")) {
        printf("{\"lookup\":[");
        for (unsigned i = 0; i < 8; i++)
            printf("%s[%u,%u]", i ? "," : "", i,
                   ifn_infer_batch_ticket_matches((i & 1) != 0, (i & 2) ? 1 : 2, (i & 4) ? 1 : 0));
        puts("]}");
        return 0;
    }
    assert(argc == 2);
    ifn_handle_init();
    const void *raw = NULL;
    assert(!ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &raw, NULL));
    ifn_batch_api = raw;
    assert(ifn_batch_api && ifn_batch_api->struct_size == sizeof *ifn_batch_api &&
           ifn_batch_api->version == 1);
    assert(ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_API, 2, &raw, NULL) ==
               IFN_UNSUPPORTED &&
           !raw);
    assert(!ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_LIFECYCLE_API, 1, &raw, NULL));
    ifn_batch_lifecycle = raw;
    assert(ifn_batch_lifecycle && ifn_batch_lifecycle->struct_size == sizeof *ifn_batch_lifecycle &&
           ifn_batch_lifecycle->version == 1);
    assert(ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_LIFECYCLE_API, 2, &raw, NULL) ==
               IFN_UNSUPPORTED &&
           !raw);
    assert(ifn_batch_lifecycle->begin(NULL, NULL) == IFN_INVALID_ARGUMENT);
    assert(ifn_batch_lifecycle->step(NULL, NULL) == IFN_INVALID_ARGUMENT);
    assert(ifn_batch_lifecycle->retire(NULL, 0, NULL) == IFN_INVALID_ARGUMENT);
    assert(!ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &raw, NULL));
    ifn_batch_refill = raw;
    assert(ifn_batch_refill && ifn_batch_refill->struct_size == sizeof *ifn_batch_refill &&
           ifn_batch_refill->version == 1);
    assert(ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 2, &raw, NULL) ==
               IFN_UNSUPPORTED &&
           !raw);
    assert(!ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 1, &raw, NULL));
    ifn_batch_prefill = raw;
    assert(ifn_batch_prefill->struct_size == sizeof *ifn_batch_prefill &&
           ifn_batch_prefill->version == 1);
    assert(ifn_handle_api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 2, &raw, NULL) ==
               IFN_UNSUPPORTED &&
           !raw);
    ifn_batch_mtp_profile();
    ifn_batch_prefill_isolation();
    ifn_batch_refill_isolation();
    ifn_batch_refill_failures();
    ifn_batch_refill_rejection_and_race();
    ifn_batch_incremental_isolation();
    ifn_batch_incremental_cancel_races();
    ifn_batch_incremental_failures();
    ifn_batch_isolation_and_cleanup();
    ifn_batch_cancel_races();
    ifn_batch_rejections_and_faults();
    ifn_batch_profile_admission();
    ifn_batch_text_stop(argv[1]);
    puts("provider batch: ownership, explicit profiles, limits, independent streams/cancellation, "
         "stop filtering, immutable terminal results and cleanup retry passed");
    return 0;
}
