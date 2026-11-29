/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Barrier-controlled public-table provider double. No GPU/HTTP qualification. */
#define _POSIX_C_SOURCE 200809L
#include <serving/ifn_serving.h>
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

enum {
    IFN_TEST_CREATE = 1,
    IFN_TEST_RUN = 2,
    IFN_TEST_RESULT = 4,
    IFN_TEST_CLOSE = 8,
    IFN_TEST_CANCEL = 16,
    IFN_TEST_NOTIFY = 32
};

struct ifn_infer_model {
    unsigned unused;
};

struct ifn_infer_session {
    unsigned unused;
};

struct ifn_infer_request {
    atomic_bool cancelled, sealed;
    ifn_infer_result_v1 result;
};

typedef struct {
    pthread_mutex_t gate;
    pthread_cond_t changed;
    unsigned pause, arrived, released;
    atomic_uint_fast64_t now;
    atomic_uint notices, creates, runs, closes, cancels, active, cancelling;
    atomic_bool notify_fail;
    unsigned events, close_fail, bad_event, bad_result, error_flags;
    ifn_status create_fail, run_fail, result_fail, cancel_fail;
    uint64_t features, session_features, create_advance;
    size_t allocations, fail_at, live, bytes, owners;
    ifn_serving *server;
    struct ifn_infer_model model;
    struct ifn_infer_session session;
} ifn_serving_test;

static ifn_serving_test *ifn_serving_test_current;

typedef struct {
    max_align_t alignment;
    size_t bytes;
} ifn_serving_test_allocation;

static void *ifn_serving_test_alloc(void *context, size_t bytes) {
    ifn_serving_test *t = context;
    if (++t->allocations == t->fail_at)
        return NULL;
    ifn_serving_test_allocation *p = malloc(sizeof *p + bytes);
    assert(p);
    p->bytes = bytes;
    t->live++;
    t->bytes += bytes;
    return p + 1;
}

static void ifn_serving_test_free(void *context, void *pointer) {
    ifn_serving_test *t = context;
    if (!pointer)
        return;
    ifn_serving_test_allocation *p = (ifn_serving_test_allocation *)pointer - 1;
    assert(t->live && t->bytes >= p->bytes);
    t->live--;
    t->bytes -= p->bytes;
    free(p);
}

static void ifn_serving_test_pause(ifn_serving_test *t, unsigned stage) {
    assert(!pthread_mutex_lock(&t->gate));
    if (t->pause & stage) {
        t->arrived |= stage;
        assert(!pthread_cond_broadcast(&t->changed));
        while (!(t->released & stage))
            assert(!pthread_cond_wait(&t->changed, &t->gate));
    }
    assert(!pthread_mutex_unlock(&t->gate));
}

static void ifn_serving_test_wait(ifn_serving_test *t, unsigned stage) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    while (!(t->arrived & stage))
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &deadline));
    assert(!pthread_mutex_unlock(&t->gate));
}

static void ifn_serving_test_release(ifn_serving_test *t, unsigned stage) {
    assert(!pthread_mutex_lock(&t->gate));
    t->released |= stage;
    assert(!pthread_cond_broadcast(&t->changed));
    assert(!pthread_mutex_unlock(&t->gate));
}

static uint64_t ifn_serving_test_now(void *context) {
    return atomic_load(&((ifn_serving_test *)context)->now);
}

static int ifn_serving_test_notify(void *context) {
    ifn_serving_test *t = context;
    atomic_fetch_add(&t->notices, 1);
    ifn_serving_test_pause(t, IFN_TEST_NOTIFY);
    return atomic_load(&t->notify_fail);
}

static ifn_status ifn_serving_test_backend(ifn_infer_backend_info_v1 *b, ifn_infer_error_v1 *e) {
    (void)e;
    b->max_active_runs = b->max_prepared_sessions = 1;
    return IFN_OK;
}

static ifn_status ifn_serving_test_model(ifn_infer_model *m, ifn_infer_model_info_v1 *out,
                                         ifn_infer_error_v1 *e) {
    (void)m;
    (void)e;
    out->state = IFN_HANDLE_READY;
    out->enabled_features = ifn_serving_test_current->features;
    return IFN_OK;
}

static ifn_status ifn_serving_test_session(ifn_infer_session *s, ifn_infer_session_info_v1 *out,
                                           ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    out->state = IFN_HANDLE_READY;
    out->max_active_runs = 1;
    out->enabled_features = ifn_serving_test_current->session_features;
    return IFN_OK;
}

static ifn_status ifn_serving_test_create(ifn_infer_session *s, const ifn_infer_input_v1 *i,
                                          const ifn_infer_request_config_v1 *c,
                                          ifn_infer_request **r, ifn_infer_error_v1 *e) {
    (void)s;
    (void)i;
    (void)c;
    ifn_serving_test *t = ifn_serving_test_current;
    atomic_fetch_add(&t->creates, 1);
    ifn_serving_test_pause(t, IFN_TEST_CREATE);
    atomic_fetch_add(&t->now, t->create_advance);
    *r = NULL;
    if (t->create_fail) {
        e->status = t->create_fail;
        return t->create_fail;
    }
    *r = calloc(1, sizeof **r);
    assert(*r);
    atomic_init(&(*r)->cancelled, false);
    atomic_init(&(*r)->sealed, false);
    return IFN_OK;
}

static ifn_status ifn_serving_test_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                       ifn_infer_error_v1 *error) {
    ifn_serving_test *t = ifn_serving_test_current;
    assert(atomic_fetch_add(&t->active, 1) == 0);
    atomic_fetch_add(&t->runs, 1);
    ifn_serving_test_pause(t, IFN_TEST_RUN);
    unsigned emitted = 0;
    for (unsigned i = 0; i < t->events && !atomic_load(&r->cancelled); i++) {
        ifn_infer_event_v1 event;
        IFN_INFER_INIT(event);
        char text[] = "\xc3\xa9";
        event.kind = i & 1 ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT;
        event.sequence = t->bad_event ? i + 1 : i;
        event.text = (ifn_infer_bytes){text, 2};
        emitted++;
        uint32_t action = emit(context, &event);
        memset(text, 'X', 2); /* consumer must own copied bytes */
        if (action == IFN_CALLBACK_CANCEL)
            atomic_store(&r->cancelled, true);
    }
    ifn_status status = t->run_fail                  ? t->run_fail
                        : atomic_load(&r->cancelled) ? IFN_CANCELLED
                                                     : IFN_OK;
    IFN_INFER_INIT(r->result);
    r->result.status = status;
    r->result.finish_reason = status == IFN_OK          ? IFN_FINISH_EOS_V1
                              : status == IFN_CANCELLED ? IFN_FINISH_CANCELLED_V1
                                                        : IFN_FINISH_ERROR_V1;
    r->result.input_tokens = 12;
    r->result.generated_tokens = emitted;
    if (status && status != IFN_CANCELLED) {
        error->status = status;
        error->provider = IFN_PROVIDER_CUDA;
        error->provider_code = 111;
        strcpy(error->message, "primary failure");
    }
    error->flags = t->error_flags;
    atomic_store(&r->sealed, true);
    assert(atomic_fetch_sub(&t->active, 1) == 1);
    return status;
}

static ifn_status ifn_serving_test_result(const ifn_infer_request *r, ifn_infer_result_v1 *out,
                                          ifn_infer_error_v1 *e) {
    ifn_serving_test *t = ifn_serving_test_current;
    ifn_serving_test_pause(t, IFN_TEST_RESULT);
    if (t->result_fail) {
        e->status = t->result_fail;
        return t->result_fail;
    }
    *out = r->result;
    if (t->bad_result)
        out->prefix_reused_tokens = 1;
    return IFN_OK;
}

static ifn_status ifn_serving_test_cancel(ifn_infer_request *r, uint32_t *d,
                                          ifn_infer_error_v1 *e) {
    ifn_serving_test *t = ifn_serving_test_current;
    atomic_fetch_add(&t->cancels, 1);
    atomic_fetch_add(&t->cancelling, 1);
    ifn_serving_test_pause(t, IFN_TEST_CANCEL);
    *d = atomic_load(&r->sealed) ? IFN_CANCEL_TOO_LATE : IFN_CANCEL_ACCEPTED;
    if (*d == IFN_CANCEL_ACCEPTED)
        atomic_store(&r->cancelled, true);
    atomic_fetch_sub(&t->cancelling, 1);
    if (t->cancel_fail && e)
        e->status = t->cancel_fail;
    return t->cancel_fail;
}

static ifn_status ifn_serving_test_close(ifn_infer_request **r, ifn_infer_error_v1 *e) {
    ifn_serving_test *t = ifn_serving_test_current;
    assert(!atomic_load(&t->cancelling));
    atomic_fetch_add(&t->closes, 1);
    ifn_serving_test_pause(t, IFN_TEST_CLOSE);
    if (t->close_fail) {
        t->close_fail--;
        if (e) {
            e->status = IFN_GPU_ERROR;
            e->provider = IFN_PROVIDER_CUDA;
            e->provider_code = 222;
        }
        return IFN_GPU_ERROR;
    }
    free(*r);
    *r = NULL;
    return IFN_OK;
}

static const ifn_infer_api_v1 ifn_serving_test_api = {.struct_size = sizeof(ifn_infer_api_v1),
                                                      .abi_major = 1,
                                                      .abi_minor = 1,
                                                      .backend_info = ifn_serving_test_backend,
                                                      .model_info = ifn_serving_test_model,
                                                      .session_info = ifn_serving_test_session,
                                                      .request_create = ifn_serving_test_create,
                                                      .request_run = ifn_serving_test_run,
                                                      .request_cancel = ifn_serving_test_cancel,
                                                      .request_result = ifn_serving_test_result,
                                                      .request_close = ifn_serving_test_close};

static ifn_serving_config ifn_serving_test_config(ifn_serving_test *t) {
    ifn_serving_config c = {0};
    c.struct_size = sizeof c;
    c.retained = 4;
    c.queued = 3;
    c.per_principal = 2;
    c.ring_slots = 4;
    c.event_bytes = 8;
    c.max_envelope_bytes = 4096;
    c.queue_wait_ns = 100;
    c.allocator = (ifn_infer_allocator){t, ifn_serving_test_alloc, ifn_serving_test_free};
    c.now_ns = ifn_serving_test_now;
    c.notify = ifn_serving_test_notify;
    c.context = t;
    return c;
}

static void ifn_serving_test_init(ifn_serving_test *t) {
    memset(t, 0, sizeof *t);
    assert(!pthread_mutex_init(&t->gate, NULL));
    assert(!pthread_cond_init(&t->changed, NULL));
    atomic_init(&t->now, 1000);
    atomic_init(&t->notify_fail, false);
    atomic_init(&t->notices, 0);
    atomic_init(&t->creates, 0);
    atomic_init(&t->runs, 0);
    atomic_init(&t->closes, 0);
    atomic_init(&t->cancels, 0);
    atomic_init(&t->active, 0);
    atomic_init(&t->cancelling, 0);
    t->events = 3;
    t->features = t->session_features = IFN_INFER_CAP_TEXT_CHAT;
    ifn_serving_test_current = t;
}

static void ifn_serving_test_start(ifn_serving_test *t) {
    ifn_serving_config c = ifn_serving_test_config(t);
    assert(ifn_serving_create(&c, &t->server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t->server, &ifn_serving_test_api, &t->model, &t->session) ==
           IFN_SERVING_OK);
}

typedef struct {
    ifn_serving_test *test;
    ifn_infer_input_v1 input;
    ifn_infer_request_config_v1 request;
} ifn_serving_test_owner;

static void ifn_serving_test_owner_free(void *context, void *pointer) {
    assert(context == pointer);
    ifn_serving_test_owner *owner = pointer;
    assert(owner->test->owners);
    owner->test->owners--;
    free(owner);
}

static ifn_serving_envelope ifn_serving_test_envelope(ifn_serving_test *t, const char *principal) {
    ifn_serving_test_owner *owner = calloc(1, sizeof *owner);
    assert(owner);
    owner->test = t;
    t->owners++;
    IFN_INFER_INIT(owner->input);
    owner->input.kind = IFN_INPUT_CHAT;
    IFN_INFER_INIT(owner->request);
    owner->request.output_kind = IFN_OUTPUT_TEXT;
    owner->request.max_event_bytes = 8;
    owner->request.max_output_tokens = 128;
    return (ifn_serving_envelope){&owner->input, &owner->request,
                                  owner,         ifn_serving_test_owner_free,
                                  sizeof *owner, {principal, strlen(principal)},
                                  10000};
}

static ifn_serving_id ifn_serving_test_submit(ifn_serving_test *t, const char *principal) {
    ifn_serving_envelope e = ifn_serving_test_envelope(t, principal);
    ifn_serving_id id;
    assert(ifn_serving_submit(t->server, &e, &id) == IFN_SERVING_OK);
    return id;
}

static void ifn_serving_test_dispatch(ifn_serving_test *t, ifn_serving_id expected) {
    ifn_serving_id id;
    assert(ifn_serving_dispatch(t->server, &id) == IFN_SERVING_OK);
    assert(id.slot == expected.slot && id.generation == expected.generation);
}

static void *ifn_serving_test_step(void *context) {
    ifn_serving_test *t = context;
    ifn_serving_status status = ifn_serving_worker_step(t->server);
    assert(status == IFN_SERVING_OK || status == IFN_SERVING_PROVIDER_ERROR);
    return NULL;
}

static pthread_t ifn_serving_test_thread(ifn_serving_test *t) {
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, ifn_serving_test_step, t));
    return thread;
}

static ifn_serving_result ifn_serving_test_get(ifn_serving_test *t, ifn_serving_id id) {
    ifn_serving_result r;
    assert(ifn_serving_result_get(t->server, id, &r) == IFN_SERVING_OK);
    return r;
}

static void ifn_serving_test_end(ifn_serving_test *t) {
    if (t->server) {
        ifn_serving_shutdown(t->server);
        assert(ifn_serving_worker_unbind(t->server) == IFN_SERVING_OK);
        assert(!ifn_serving_ack(t->server));
        assert(ifn_serving_destroy(&t->server) == IFN_SERVING_OK);
    }
    assert(!t->live && !t->bytes && !t->owners);
    assert(!pthread_cond_destroy(&t->changed));
    assert(!pthread_mutex_destroy(&t->gate));
}

static void ifn_serving_test_basic(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    size_t allocations = t.allocations;
    ifn_serving_test_step(&t);
    assert(t.allocations == allocations); /* dispatch/emission allocates no core storage */
    assert(atomic_load(&t.notices) == 1);
    assert(ifn_serving_ack(t.server));
    for (unsigned i = 0; i < t.events; i++) {
        char buffer[8];
        size_t bytes;
        uint32_t kind;
        uint64_t sequence;
        assert(ifn_serving_read(t.server, id, buffer, 1, &bytes, &kind, &sequence) ==
               IFN_SERVING_SMALL_BUFFER);
        assert(bytes == 2);
        assert(ifn_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
               IFN_SERVING_OK);
        assert(sequence == i && kind == (i & 1 ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT));
        assert(!memcmp(buffer, "\xc3\xa9", 2));
    }
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.native_called && r.native_status == IFN_OK && !r.reason);
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_TOO_LATE);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_id replacement = ifn_serving_test_submit(&t, "alice");
    assert(replacement.slot == id.slot && replacement.generation != id.generation);
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_STALE);
    ifn_serving_test_dispatch(&t, replacement);
    ifn_serving_test_step(&t);
    assert(ifn_serving_test_get(&t, replacement).native_status == IFN_OK);
    assert(ifn_serving_retire(t.server, replacement) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_limits(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    char principal[] = "alice";
    ifn_serving_envelope initial = ifn_serving_test_envelope(&t, principal);
    ifn_serving_id a;
    assert(ifn_serving_submit(t.server, &initial, &a) == IFN_SERVING_OK);
    memset(principal, 'X', sizeof principal - 1); /* admission copied identity */
    ifn_serving_id b = ifn_serving_test_submit(&t, "alice");
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
    ifn_serving_id rejected;
    assert(ifn_serving_submit(t.server, &e, &rejected) == IFN_SERVING_PRINCIPAL_FULL);
    e.release(e.owner, e.owner);
    ifn_serving_id c = ifn_serving_test_submit(&t, "bob");
    e = ifn_serving_test_envelope(&t, "carol");
    assert(ifn_serving_submit(t.server, &e, &rejected) == IFN_SERVING_GLOBAL_FULL);
    e.release(e.owner, e.owner);
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_test_step(&t);
    e = ifn_serving_test_envelope(&t, "alice");
    assert(ifn_serving_submit(t.server, &e, &rejected) == IFN_SERVING_PRINCIPAL_FULL);
    e.release(e.owner, e.owner); /* completed but draining still charged */
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, c) == IFN_SERVING_OK);
    assert(atomic_load(&t.creates) == 1);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_queued_deadline(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    atomic_store(&t.now, 1100);
    ifn_serving_tick(t.server);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.reason == IFN_SERVING_REASON_DEADLINE && r.cleanup_complete && !r.native_called);
    assert(!atomic_load(&t.creates));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_cancel_at(unsigned stage, bool detached, bool expired) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = stage;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, stage);
    if (expired) {
        atomic_store(&t.now, 10000);
        ifn_serving_tick(t.server);
    } else if (detached)
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    else
        assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
               IFN_SERVING_OK);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    assert(ifn_serving_destroy(&t.server) == IFN_SERVING_BUSY);
    assert(t.owners == 1); /* detach cannot free a live worker envelope */
    ifn_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    if (detached) {
        ifn_serving_poll(t.server);
        assert(!t.owners);
    } else {
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.cleanup_complete &&
               r.reason == (expired ? IFN_SERVING_REASON_DEADLINE : IFN_SERVING_REASON_CANCEL));
        assert(stage != IFN_TEST_CREATE || !r.native_called);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    }
    assert(ifn_serving_ready(t.server));
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_late_cancel(unsigned stage) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = stage;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, stage);
    uint32_t disposition;
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, &disposition, NULL) ==
           IFN_SERVING_TOO_LATE);
    ifn_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.native_status == IFN_OK && !r.reason && r.native_finish == IFN_FINISH_EOS_V1);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_provider_failures(void) {
    for (unsigned mode = 0; mode < 6; mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        if (mode == 0)
            t.create_fail = IFN_BUSY;
        if (mode == 1)
            t.run_fail = IFN_GPU_ERROR;
        if (mode == 2)
            t.result_fail = IFN_GPU_ERROR;
        if (mode == 3)
            t.bad_event = 1;
        if (mode == 4)
            atomic_store(&t.notify_fail, true);
        if (mode == 5)
            t.bad_result = 1;
        ifn_serving_test_start(&t);
        ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        assert(!ifn_serving_ready(t.server));
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.cleanup_complete);
        assert(r.reason == (mode == 4 ? IFN_SERVING_REASON_NOTIFY : IFN_SERVING_REASON_PROVIDER));
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_backpressure(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.events = 5;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.reason == IFN_SERVING_REASON_BACKPRESSURE);
    assert(r.native_status == IFN_CANCELLED && ifn_serving_ack(t.server));
    assert(ifn_serving_ready(t.server));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_cleanup_retry(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.close_fail = 1;
    t.run_fail = IFN_GPU_ERROR;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(!r.cleanup_complete && r.error.provider_code == 111 &&
           r.cleanup_error.provider_code == 222);
    assert(!ifn_serving_ready(t.server));
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    char data[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    while (ifn_serving_read(t.server, id, data, sizeof data, &bytes, &kind, &sequence) ==
           IFN_SERVING_OK) {
    }
    assert(!ifn_serving_ack(t.server));
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
    assert(ifn_serving_ack(t.server)); /* observed terminal, but cleanup publication is new */
    r = ifn_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.close_status == IFN_GPU_ERROR);
    assert(atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 2);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_allocation_failures(void) {
    for (size_t fail = 1; fail <= 3; fail++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        t.fail_at = fail;
        ifn_serving_config c = ifn_serving_test_config(&t);
        ifn_serving_status status = ifn_serving_create(&c, &t.server);
        if (fail < 3)
            assert(status == IFN_SERVING_MEMORY && !t.server);
        else {
            assert(status == IFN_SERVING_OK);
            assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
                   IFN_SERVING_OK);
            ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
            ifn_serving_id id;
            assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_MEMORY);
            e.release(e.owner, e.owner);
            t.fail_at = 0;
            id = ifn_serving_test_submit(&t, "alice");
            assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        }
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_shutdown(unsigned stage) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = stage;
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob");
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, stage);
    ifn_serving_shutdown(t.server);
    assert(!ifn_serving_ready(t.server));
    assert(ifn_serving_test_get(&t, b).reason == IFN_SERVING_REASON_SHUTDOWN);
    ifn_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    assert(atomic_load(&t.creates) == 1);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_wake_race(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_NOTIFY;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_NOTIFY);
    assert(ifn_serving_ack(t.server)); /* publication preceded a delayed notification */
    char buffer[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    assert(ifn_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
           IFN_SERVING_OK);
    assert(!ifn_serving_ack(t.server));
    ifn_serving_test_release(&t, IFN_TEST_NOTIFY);
    assert(!pthread_join(worker, NULL));
    assert(ifn_serving_ack(t.server));
    assert(atomic_load(&t.notices) >= 2);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_rejected_requests(void) {
    const ifn_status failures[] = {IFN_INVALID_ARGUMENT, IFN_OUT_OF_MEMORY, IFN_UNSUPPORTED,
                                   IFN_LIMIT};
    for (size_t i = 0; i < sizeof failures / sizeof *failures; i++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        t.create_fail = failures[i];
        ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.reason == IFN_SERVING_REASON_REJECTED && r.native_status == failures[i]);
        assert(!r.native_called && r.cleanup_complete && ifn_serving_ready(t.server));
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        t.create_fail = IFN_OK;
        id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        assert(ifn_serving_test_get(&t, id).native_status == IFN_OK);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_before_native(void) {
    for (unsigned before_create = 0; before_create < 3; before_create++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        if (before_create == 2)
            assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
                   IFN_SERVING_OK);
        else if (before_create)
            atomic_store(&t.now, 10000);
        else
            t.create_advance = 9000;
        ifn_serving_test_step(&t);
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.reason ==
                   (before_create == 2 ? IFN_SERVING_REASON_CANCEL : IFN_SERVING_REASON_DEADLINE) &&
               !r.native_called && r.cleanup_complete);
        assert(atomic_load(&t.creates) == !before_create && !atomic_load(&t.runs));
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_registry_full(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    const char *principals[] = {"a", "b", "c", "d"};
    ifn_serving_id ids[4];
    for (unsigned i = 0; i < 4; i++) {
        ids[i] = ifn_serving_test_submit(&t, principals[i]);
        ifn_serving_test_dispatch(&t, ids[i]);
        ifn_serving_test_step(&t);
        assert(ifn_serving_test_get(&t, ids[i]).cleanup_complete);
    }
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "e");
    ifn_serving_id id;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_GLOBAL_FULL);
    e.release(e.owner, e.owner);
    for (unsigned i = 0; i < 4; i++)
        assert(ifn_serving_retire(t.server, ids[i]) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_invalid(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.ring_slots = 3;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_INVALID);
    c = ifn_serving_test_config(&t);
    c.retained = 1025;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_INVALID);
    ifn_serving_test_start(&t);
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
    ifn_serving_id id;
    ((ifn_infer_request_config_v1 *)e.request)->cache_scope = (ifn_infer_bytes){"not-admitted", 12};
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_INVALID);
    ((ifn_infer_request_config_v1 *)e.request)->cache_scope = (ifn_infer_bytes){0};
    e.owned_bytes = 5000;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_INVALID);
    e.release(e.owner, e.owner);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
    t.features = 0;
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_PROVIDER_ERROR);
    t.features = IFN_INFER_CAP_TEXT_CHAT;
    t.session_features = 0;
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_PROVIDER_ERROR);
    ifn_infer_api_v1 invalid = ifn_serving_test_api;
    invalid.request_cancel = NULL;
    assert(ifn_serving_worker_bind(t.server, &invalid, &t.model, &t.session) ==
           IFN_SERVING_INVALID);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_one_slot(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob");
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_id unavailable;
    assert(ifn_serving_dispatch(t.server, &unavailable) == IFN_SERVING_BUSY);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_BUSY);
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    ifn_serving_test_dispatch(&t, b);
    ifn_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 2);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

typedef struct {
    ifn_serving_test *test;
    ifn_serving_id id;
    ifn_serving_status status;
} ifn_serving_test_cancel_task;

static void *ifn_serving_test_cancel_thread(void *context) {
    ifn_serving_test_cancel_task *task = context;
    task->status =
        ifn_serving_cancel(task->test->server, task->id, IFN_SERVING_REASON_CANCEL, NULL, NULL);
    return NULL;
}

static void ifn_serving_test_cancel_close_race(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN | IFN_TEST_CANCEL | IFN_TEST_RESULT;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_test_cancel_task task = {&t, id, IFN_SERVING_INVALID};
    pthread_t loop;
    assert(!pthread_create(&loop, NULL, ifn_serving_test_cancel_thread, &task));
    ifn_serving_test_wait(&t, IFN_TEST_CANCEL);
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    ifn_serving_test_wait(&t, IFN_TEST_RESULT);
    assert(!atomic_load(&t.closes)); /* cancel owns the published pointer */
    ifn_serving_test_release(&t, IFN_TEST_RESULT);
    ifn_serving_test_release(&t, IFN_TEST_CANCEL);
    assert(!pthread_join(loop, NULL));
    assert(!pthread_join(worker, NULL));
    assert(task.status == IFN_SERVING_TOO_LATE);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.native_status == IFN_CANCELLED && r.reason == IFN_SERVING_REASON_CANCEL &&
           r.cleanup_complete);
    assert(ifn_serving_ready(t.server));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_control_failure(bool poisoned) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    if (poisoned)
        t.error_flags = IFN_INFER_ERR_SESSION_POISONED;
    else
        t.cancel_fail = IFN_GPU_ERROR;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_status status =
        ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL);
    assert(status == (poisoned ? IFN_SERVING_OK : IFN_SERVING_PROVIDER_ERROR));
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result result = ifn_serving_test_get(&t, id);
    assert(!ifn_serving_ready(t.server) && result.cleanup_complete);
    if (poisoned)
        assert(result.error.flags & IFN_INFER_ERR_SESSION_POISONED);
    else
        assert(result.cancel_status == IFN_GPU_ERROR &&
               result.cancel_error.status == IFN_GPU_ERROR);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_unresponsive(const char *path) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    ifn_serving_test_start(&t);
    pid_t child = fork();
    assert(child >= 0);
    if (!child)
        for (;;)
            pause();
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    (void)ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_shutdown(t.server);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    assert(ifn_serving_destroy(&t.server) == IFN_SERVING_BUSY);
    ifn_serving_result result;
    assert(ifn_serving_result_get(t.server, id, &result) == IFN_SERVING_NOT_READY);
    FILE *f = fopen(path, "w");
    assert(f);
    fprintf(f, "[%ld,%ld]\n", (long)getpid(), (long)child);
    assert(!fclose(f));
    /* Intentionally unresponsive fake provider, only inside owned subprocess. */
    for (;;)
        pause();
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--unresponsive")) {
        ifn_serving_test_unresponsive(argv[2]);
        return 1;
    }
    assert(argc == 1);
    ifn_serving_test_control_failure(false);
    ifn_serving_test_control_failure(true);
    ifn_serving_test_rejected_requests();
    ifn_serving_test_before_native();
    ifn_serving_test_registry_full();
    ifn_serving_test_invalid();
    ifn_serving_test_one_slot();
    ifn_serving_test_cancel_close_race();
    ifn_serving_test_basic();
    ifn_serving_test_limits();
    ifn_serving_test_queued_deadline();
    ifn_serving_test_cancel_at(IFN_TEST_CREATE, false, false);
    ifn_serving_test_cancel_at(IFN_TEST_RUN, false, false);
    ifn_serving_test_cancel_at(IFN_TEST_CREATE, true, false);
    ifn_serving_test_cancel_at(IFN_TEST_RUN, true, false);
    ifn_serving_test_cancel_at(IFN_TEST_CREATE, false, true);
    ifn_serving_test_cancel_at(IFN_TEST_RUN, false, true);
    ifn_serving_test_late_cancel(IFN_TEST_RESULT);
    ifn_serving_test_late_cancel(IFN_TEST_CLOSE);
    ifn_serving_test_provider_failures();
    ifn_serving_test_backpressure();
    ifn_serving_test_cleanup_retry();
    ifn_serving_test_allocation_failures();
    ifn_serving_test_shutdown(IFN_TEST_CREATE);
    ifn_serving_test_shutdown(IFN_TEST_RUN);
    ifn_serving_test_shutdown(IFN_TEST_CLOSE);
    ifn_serving_test_wake_race();
    puts("serving: lifecycle, ownership, bounded admission/output, cancellation, deadlines, "
         "cleanup and wake races passed");
    return 0;
}
