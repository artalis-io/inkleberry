/* Shared CPU-only public-provider fixture; no private runtime headers. */
#ifndef IFN_TEST_SERVING_PROVIDER_H
#define IFN_TEST_SERVING_PROVIDER_H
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
    unsigned char scope[64];
    size_t scope_bytes;
    char batch_text[128];
    unsigned batch_events;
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
    uint64_t features, session_features, create_advance, reused_tokens;
    unsigned char captured_scope[64];
    size_t captured_scope_bytes;
    uint64_t captured_required_features;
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

static inline void *ifn_serving_test_alloc(void *context, size_t bytes) {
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

static inline void ifn_serving_test_free(void *context, void *pointer) {
    ifn_serving_test *t = context;
    if (!pointer)
        return;
    ifn_serving_test_allocation *p = (ifn_serving_test_allocation *)pointer - 1;
    assert(t->live && t->bytes >= p->bytes);
    t->live--;
    t->bytes -= p->bytes;
    free(p);
}

static inline void ifn_serving_test_pause(ifn_serving_test *t, unsigned stage) {
    assert(!pthread_mutex_lock(&t->gate));
    if (t->pause & stage) {
        t->arrived |= stage;
        assert(!pthread_cond_broadcast(&t->changed));
        while (!(t->released & stage))
            assert(!pthread_cond_wait(&t->changed, &t->gate));
    }
    assert(!pthread_mutex_unlock(&t->gate));
}

static inline void ifn_serving_test_wait(ifn_serving_test *t, unsigned stage) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    while (!(t->arrived & stage))
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &deadline));
    assert(!pthread_mutex_unlock(&t->gate));
}

static inline void ifn_serving_test_release(ifn_serving_test *t, unsigned stage) {
    assert(!pthread_mutex_lock(&t->gate));
    t->released |= stage;
    assert(!pthread_cond_broadcast(&t->changed));
    assert(!pthread_mutex_unlock(&t->gate));
}

static inline uint64_t ifn_serving_test_now(void *context) {
    return atomic_load(&((ifn_serving_test *)context)->now);
}

static inline int ifn_serving_test_notify(void *context) {
    ifn_serving_test *t = context;
    atomic_fetch_add(&t->notices, 1);
    ifn_serving_test_pause(t, IFN_TEST_NOTIFY);
    return atomic_load(&t->notify_fail);
}

static inline ifn_status ifn_serving_test_backend(ifn_infer_backend_info_v1 *b,
                                                  ifn_infer_error_v1 *e) {
    (void)e;
    b->max_active_runs = b->max_prepared_sessions = 1;
    b->compiled_features = ifn_serving_test_current->features;
    return IFN_OK;
}

static inline ifn_status ifn_serving_test_model(ifn_infer_model *m, ifn_infer_model_info_v1 *out,
                                                ifn_infer_error_v1 *e) {
    (void)m;
    (void)e;
    out->state = IFN_HANDLE_READY;
    out->enabled_features = ifn_serving_test_current->features;
    out->supported_features = ifn_serving_test_current->features;
    return IFN_OK;
}

static inline ifn_status ifn_serving_test_session(ifn_infer_session *s,
                                                  ifn_infer_session_info_v1 *out,
                                                  ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    out->state = IFN_HANDLE_READY;
    out->max_active_runs = 1;
    out->enabled_features = ifn_serving_test_current->session_features;
    return IFN_OK;
}

static inline ifn_status ifn_serving_test_create(ifn_infer_session *s, const ifn_infer_input_v1 *i,
                                                 const ifn_infer_request_config_v1 *c,
                                                 ifn_infer_request **r, ifn_infer_error_v1 *e) {
    (void)s;
    (void)i;
    (void)c;
    ifn_serving_test *t = ifn_serving_test_current;
    assert(c->cache_scope.bytes <= sizeof t->captured_scope);
    t->captured_scope_bytes = (size_t)c->cache_scope.bytes;
    if (c->cache_scope.bytes)
        memcpy(t->captured_scope, c->cache_scope.data, (size_t)c->cache_scope.bytes);
    t->captured_required_features = c->required_features;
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
    (*r)->scope_bytes = (size_t)c->cache_scope.bytes;
    if ((*r)->scope_bytes)
        memcpy((*r)->scope, c->cache_scope.data, (*r)->scope_bytes);
    atomic_init(&(*r)->cancelled, false);
    atomic_init(&(*r)->sealed, false);
    return IFN_OK;
}

static inline ifn_status ifn_serving_test_run(ifn_infer_request *r, ifn_infer_emit_fn emit,
                                              void *context, ifn_infer_error_v1 *error) {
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
    r->result.prefix_reused_tokens = t->reused_tokens;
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

static inline ifn_status ifn_serving_test_result(const ifn_infer_request *r,
                                                 ifn_infer_result_v1 *out, ifn_infer_error_v1 *e) {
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

static inline ifn_status ifn_serving_test_cancel(ifn_infer_request *r, uint32_t *d,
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

static inline ifn_status ifn_serving_test_close(ifn_infer_request **r, ifn_infer_error_v1 *e) {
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

static inline ifn_serving_config ifn_serving_test_config(ifn_serving_test *t) {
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

static inline void ifn_serving_test_init(ifn_serving_test *t) {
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

static inline void ifn_serving_test_start(ifn_serving_test *t) {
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

static inline void ifn_serving_test_owner_free(void *context, void *pointer) {
    assert(context == pointer);
    ifn_serving_test_owner *owner = pointer;
    assert(owner->test->owners);
    owner->test->owners--;
    free(owner);
}

static inline ifn_serving_envelope ifn_serving_test_envelope(ifn_serving_test *t,
                                                             const char *principal) {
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
                                  10000,         NULL};
}

static inline ifn_serving_id ifn_serving_test_submit(ifn_serving_test *t, const char *principal) {
    ifn_serving_envelope e = ifn_serving_test_envelope(t, principal);
    ifn_serving_id id;
    assert(ifn_serving_submit(t->server, &e, &id) == IFN_SERVING_OK);
    return id;
}

static inline void ifn_serving_test_dispatch(ifn_serving_test *t, ifn_serving_id expected) {
    ifn_serving_id id;
    assert(ifn_serving_dispatch(t->server, &id) == IFN_SERVING_OK);
    assert(id.slot == expected.slot && id.generation == expected.generation);
}

static inline void *ifn_serving_test_step(void *context) {
    ifn_serving_test *t = context;
    ifn_serving_status status = ifn_serving_worker_step(t->server);
    assert(status == IFN_SERVING_OK || status == IFN_SERVING_PROVIDER_ERROR);
    return NULL;
}

static inline pthread_t ifn_serving_test_thread(ifn_serving_test *t) {
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, ifn_serving_test_step, t));
    return thread;
}

static inline ifn_serving_result ifn_serving_test_get(ifn_serving_test *t, ifn_serving_id id) {
    ifn_serving_result r;
    assert(ifn_serving_result_get(t->server, id, &r) == IFN_SERVING_OK);
    return r;
}

static inline void ifn_serving_test_end(ifn_serving_test *t) {
    if (t->server) {
        ifn_serving_shutdown(t->server);
        assert(ifn_serving_worker_unbind(t->server) == IFN_SERVING_OK);
        assert(!ifn_serving_ack(t->server));
        ifn_serving_metrics metrics;
        assert(ifn_serving_metrics_get(t->server, &metrics) == IFN_SERVING_OK);
        assert(!metrics.retained && !metrics.active && !metrics.queued);
        assert(metrics.admitted == metrics.retired);
        uint64_t outcomes = 0;
        for (unsigned i = 0; i < IFN_SERVING_OUTCOMES; i++)
            outcomes += metrics.outcomes[i];
        assert(outcomes == metrics.retired && metrics.queue_wait.count == metrics.retired);
        assert(ifn_serving_destroy(&t->server) == IFN_SERVING_OK);
    }
    assert(!t->live && !t->bytes && !t->owners);
    assert(!pthread_cond_destroy(&t->changed));
    assert(!pthread_mutex_destroy(&t->gate));
}

#endif
