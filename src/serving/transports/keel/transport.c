/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include <serving/ifn_transport_keel.h>
#include "deadline.h"
#include <keel/keel.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
#if KL_VERSION_NUMBER != 30604
#error "This adapter is qualified against pinned Keel 3.6.4"
#endif
#include <string.h>

typedef struct {
    KlHttpBodyReader base;
    KlAllocator *allocator;
    char method[16], path[512], content_type[128], authorization[512], api_key[512],
        api_version[64];
    unsigned char *data;
    size_t bytes, capacity, maximum;
    uint64_t started_ns;
} ifn_keel_body;

typedef struct {
    struct ifn_transport *transport;
    KlAsyncOp operation;
    KlHttpResponse *response;
    uint64_t generation, accepted_wire;
    bool used, begun, finishing, ended;
} ifn_keel_response;

struct ifn_transport {
    ifn_transport_config config;
    KlAllocator allocator;
    KlHttpServer server;
    KlWakeup wakeup;
    ifn_keel_response *responses;
    uint64_t generation;
    int64_t timer;
    bool initialized, watching, running, stopped, announced, failed;
};

static void *ifn_keel_allocate(void *context, size_t bytes) {
    ifn_transport *t = context;
    return t->config.allocator.allocate(t->config.allocator.context, bytes);
}

static void ifn_keel_release(void *context, void *p, size_t bytes) {
    (void)bytes;
    ifn_transport *t = context;
    t->config.allocator.release(t->config.allocator.context, p);
}

static void *ifn_keel_resize(void *context, void *p, size_t old, size_t bytes) {
    void *next = ifn_keel_allocate(context, bytes);
    if (next) {
        if (p)
            memcpy(next, p, old < bytes ? old : bytes);
        if (p)
            ifn_keel_release(context, p, old);
    }
    return next;
}

static ifn_keel_response *ifn_keel_lookup(ifn_transport *t, ifn_transport_id id) {
    if (!t || id.slot >= t->config.connections)
        return NULL;
    ifn_keel_response *r = &t->responses[id.slot];
    return r->used && r->generation == id.generation ? r : NULL;
}

static ifn_transport_id ifn_keel_id(ifn_keel_response *r) {
    return (ifn_transport_id){(uint32_t)(r - r->transport->responses), r->generation};
}

static void ifn_keel_retired(ifn_keel_response *r, int completed) {
    ifn_transport *t = r->transport;
    ifn_transport_id id = ifn_keel_id(r);
    r->used = false;
    r->response = NULL;
    t->config.callbacks.closed(t->config.callbacks.context, id, completed);
}

static void ifn_keel_resume(KlAsyncOp *op, void *context) {
    (void)op;
    ifn_keel_retired(context, 1);
}

static void ifn_keel_cancel(KlAsyncOp *op, void *context) {
    (void)op;
    ifn_keel_response *r = context;
    /* A response already finished, ended and drained meets the completion
     * test of ifn_keel_complete, which runs only on the next tick. On a
     * completion backend the drain finishes asynchronously, so a client that
     * read the answer and closed can be seen first: it is still complete
     * (AX44-2; found and verified on Linux pollcomp in Jev Bush's copy). */
    if (r->used)
        ifn_keel_retired(r, r->finishing && r->ended && r->response &&
                                !kl_http_response_stream_pending(r->response));
}

static void ifn_keel_writable(void *context) {
    ifn_keel_response *r = context;
    if (r->used)
        r->transport->config.callbacks.writable(r->transport->config.callbacks.context,
                                                ifn_keel_id(r));
}

static int ifn_keel_body_data(KlHttpBodyReader *base, const char *data, size_t bytes) {
    ifn_keel_body *b = (void *)base;
    if (bytes > b->maximum - b->bytes)
        return -1;
    size_t needed = b->bytes + bytes;
    if (needed > b->capacity) {
        size_t capacity = b->capacity ? b->capacity : 4096;
        if (capacity > b->maximum)
            capacity = b->maximum;
        while (capacity < needed)
            capacity = capacity > b->maximum / 2 ? b->maximum : capacity * 2;
        unsigned char *p = kl_realloc(b->allocator, b->data, b->capacity, capacity);
        if (!p)
            return -1;
        b->data = p;
        b->capacity = capacity;
    }
    if (bytes)
        memcpy(b->data + b->bytes, data, bytes);
    b->bytes += bytes;
    return 0;
}

static void ifn_keel_body_end(KlHttpBodyReader *base) {
    (void)base;
}

static void ifn_keel_body_destroy(KlHttpBodyReader *base) {
    ifn_keel_body *b = (void *)base;
    kl_free(b->allocator, b->data, b->capacity);
    kl_free(b->allocator, b, sizeof *b);
}

static int ifn_keel_copy(char *out, size_t capacity, const char *text, size_t bytes) {
    if (bytes >= capacity || (bytes && !text))
        return -1;
    if (bytes)
        memcpy(out, text, bytes);
    out[bytes] = 0;
    return 0;
}

static KlHttpBodyReader *ifn_keel_body_create(KlAllocator *allocator, const KlHttpRequest *req,
                                              void *context) {
    ifn_transport *t = context;
    ifn_keel_body *b = kl_malloc(allocator, sizeof *b);
    if (!b)
        return NULL;
    memset(b, 0, sizeof *b);
    b->allocator = allocator;
    b->maximum = t->config.body_bytes;
    b->started_ns = t->config.now_ns(t->config.clock_context);
    b->base = (KlHttpBodyReader){ifn_keel_body_data, ifn_keel_body_end, ifn_keel_body_end,
                                 ifn_keel_body_destroy};
    size_t ct_bytes = 0, auth_bytes = 0, key_bytes = 0, version_bytes = 0;
    const char *ct = kl_http_request_header_len(req, "Content-Type", &ct_bytes);
    const char *auth = kl_http_request_header_len(req, "Authorization", &auth_bytes);
    const char *key = kl_http_request_header_len(req, "x-api-key", &key_bytes);
    const char *version = kl_http_request_header_len(req, "anthropic-version", &version_bytes);
    if (ifn_keel_copy(b->method, sizeof b->method, req->method, req->method_len) ||
        ifn_keel_copy(b->path, sizeof b->path, req->path, req->path_len) ||
        ifn_keel_copy(b->content_type, sizeof b->content_type, ct, ct_bytes) ||
        ifn_keel_copy(b->authorization, sizeof b->authorization, auth, auth_bytes) ||
        ifn_keel_copy(b->api_key, sizeof b->api_key, key, key_bytes) ||
        ifn_keel_copy(b->api_version, sizeof b->api_version, version, version_bytes)) {
        ifn_keel_body_destroy(&b->base);
        return NULL;
    }
    return &b->base;
}

static ifn_infer_bytes ifn_keel_string(const char *s) {
    return (ifn_infer_bytes){s, s ? strlen(s) : 0};
}

static void ifn_keel_deadline(KlAsyncOp *, void *);

static void ifn_keel_request(KlHttpRequest *req, KlHttpResponse *res, void *context) {
    ifn_transport *t = context;
    ifn_keel_response *r = NULL;
    for (uint32_t i = 0; i < t->config.connections; i++)
        if (!t->responses[i].used) {
            r = &t->responses[i];
            break;
        }
    if (!r || t->generation == UINT64_MAX) {
        (void)kl_http_response_error(res, 503, "Capacity exceeded");
        return;
    }
    memset(r, 0, sizeof *r);
    r->used = true;
    r->transport = t;
    r->response = res;
    r->generation = ++t->generation;
    ifn_transport_request request = {0};
    request.started_ns = t->config.now_ns(t->config.clock_context);
    if (req->body_reader) {
        ifn_keel_body *b = (void *)req->body_reader;
        request.started_ns = b->started_ns;
        request.method = ifn_keel_string(b->method);
        request.path = ifn_keel_string(b->path);
        request.content_type = ifn_keel_string(b->content_type);
        request.authorization = ifn_keel_string(b->authorization);
        request.api_key = ifn_keel_string(b->api_key);
        request.api_version = ifn_keel_string(b->api_version);
        request.body = (ifn_infer_bytes){b->data, b->bytes};
    } else {
        request.method = (ifn_infer_bytes){req->method, req->method_len};
        request.path = (ifn_infer_bytes){req->path, req->path_len};
        size_t bytes = 0;
        const char *s = kl_http_request_header_len(req, "Content-Type", &bytes);
        request.content_type = (ifn_infer_bytes){s, bytes};
        bytes = 0;
        s = kl_http_request_header_len(req, "Authorization", &bytes);
        request.authorization = (ifn_infer_bytes){s, bytes};
        bytes = 0;
        s = kl_http_request_header_len(req, "x-api-key", &bytes);
        request.api_key = (ifn_infer_bytes){s, bytes};
        bytes = 0;
        s = kl_http_request_header_len(req, "anthropic-version", &bytes);
        request.api_version = (ifn_infer_bytes){s, bytes};
    }
    /* The safety timer is sampled after the request timestamp, including the
     * no-body path. It must not turn a serving deadline into generic disconnect. */
    r->operation.on_cancel = ifn_keel_cancel;
    r->operation.on_resume = ifn_keel_resume;
    r->operation.user_data = r;
    if (!ifn_keel_deadline_after(kl_monotonic_ms(), t->config.request_timeout_ms,
                                 &r->operation.deadline_ms)) {
        r->used = false;
        r->response = NULL;
        (void)kl_http_response_error(res, 503, "Cannot schedule request timeout");
        return;
    }
    r->operation.on_deadline = ifn_keel_deadline;
    if (kl_async_suspend(&t->server, kl_http_request_conn(req), &r->operation)) {
        r->used = false;
        r->response = NULL;
        (void)kl_http_response_error(res, 503, "Cannot suspend");
        return;
    }
    t->config.callbacks.request(t->config.callbacks.context, ifn_keel_id(r), &request);
}

static void ifn_keel_deadline(KlAsyncOp *operation, void *context) {
    ifn_keel_response *r = context;
    kl_async_cancel(&r->transport->server, operation);
}

/* Complete every response the coordinator has finished whose output has left
 * the adapter. */
static void ifn_keel_complete(ifn_transport *t) {
    for (uint32_t i = 0; i < t->config.connections; i++) {
        ifn_keel_response *r = &t->responses[i];
        if (!r->used || !r->finishing || kl_http_response_stream_pending(r->response))
            continue;
        if (!r->ended) {
            if (kl_http_response_end_stream(r->response)) {
                kl_async_cancel(&t->server, &r->operation);
                continue;
            }
            r->accepted_wire += r->response->head_request ? 0 : 5;
            r->ended = true;
            if (kl_http_response_stream_pending(r->response))
                continue;
        }
        /* All owned output left the adapter, not an assertion of peer receipt. */
        kl_async_complete(&t->server, &r->operation);
    }
}

static void ifn_keel_progress(ifn_transport *t) {
    if (!t->announced && kl_http_server_bound_port(&t->server) > 0) {
        t->announced = true;
        if (t->config.callbacks.listening)
            t->config.callbacks.listening(t->config.callbacks.context,
                                          (uint16_t)kl_http_server_bound_port(&t->server));
    }
    ifn_keel_complete(t);
    t->config.callbacks.tick(t->config.callbacks.context);
    /* The pump may finish responses; complete them now rather than one tick later
     * (an idle keep-alive client otherwise waited for the next timer tick). */
    ifn_keel_complete(t);
}

static void ifn_keel_tick(void *context) {
    ifn_transport *t = context;
    ifn_keel_progress(t);
    if (!t->stopped) {
        t->timer =
            kl_timer_add(kl_http_server_event_ctx(&t->server), t->config.tick_ms, ifn_keel_tick, t);
        if (t->timer < 0) {
            t->failed = true;
            t->stopped = true;
            kl_http_server_stop(&t->server);
        }
    }
}

static void ifn_keel_wake_event(KlSocketHandle fd, KlEventMask ready, void *context) {
    (void)fd;
    (void)ready;
    ifn_transport *t = context;
    kl_wakeup_drain(&t->wakeup);
    ifn_keel_progress(t);
}

static void ifn_keel_destroy(ifn_transport **pointer) {
    if (!pointer || !*pointer)
        return;
    ifn_transport *t = *pointer;
    if (t->running)
        return;
    if (t->initialized) {
        if (t->timer >= 0)
            kl_timer_cancel(kl_http_server_event_ctx(&t->server), t->timer);
        if (t->watching)
            kl_watcher_del(kl_http_server_event_ctx(&t->server), t->wakeup.rd);
        kl_http_server_free(&t->server);
    }
    kl_wakeup_close(&t->wakeup);
    ifn_infer_allocator allocator = t->config.allocator;
    if (t->responses)
        allocator.release(allocator.context, t->responses);
    allocator.release(allocator.context, t);
    *pointer = NULL;
}

static ifn_transport_status ifn_keel_create(const ifn_transport_config *c, ifn_transport **out) {
    if (out)
        *out = NULL;
    if (strcmp(kl_version(), "3.6.4"))
        return IFN_TRANSPORT_ERROR;
    if (!c || !out || c->struct_size != sizeof *c || !c->bind_address ||
        (strcmp(c->bind_address, "127.0.0.1") && strcmp(c->bind_address, "::1")) || !c->now_ns ||
        !c->allocator.allocate || !c->allocator.release || !c->connections ||
        c->connections > 1024 || !c->read_timeout_ms || c->read_timeout_ms > INT_MAX ||
        !c->request_timeout_ms || c->request_timeout_ms > INT_MAX || !c->tick_ms ||
        c->tick_ms > 1000 || !c->body_bytes || c->body_bytes > 5u * 1024 * 1024 ||
        c->output_bytes < 1024 || c->output_bytes > 4 * 1024 * 1024 || !c->routes ||
        !c->route_count || c->route_count > 64 || !c->callbacks.request || !c->callbacks.closed ||
        !c->callbacks.writable || !c->callbacks.tick)
        return IFN_TRANSPORT_INVALID;
    ifn_transport *t = c->allocator.allocate(c->allocator.context, sizeof *t);
    if (!t)
        return IFN_TRANSPORT_ERROR;
    memset(t, 0, sizeof *t);
    t->config = *c;
    t->timer = -1;
    t->wakeup.rd = t->wakeup.wr = KL_INVALID_SOCKET;
    t->allocator = (KlAllocator){ifn_keel_allocate, ifn_keel_resize, ifn_keel_release, t};
    t->responses = ifn_keel_allocate(t, sizeof *t->responses * c->connections);
    if (!t->responses) {
        ifn_keel_destroy(&t);
        return IFN_TRANSPORT_ERROR;
    }
    memset(t->responses, 0, sizeof *t->responses * c->connections);
    KlHttpServerConfig config;
    memset(&config, 0, sizeof config);
    /* Only literal loopback values are allowed; do not retain caller storage. */
    config.bind_addr = !strcmp(c->bind_address, "::1") ? "::1" : "127.0.0.1";
    config.port = c->port;
    config.max_connections = (int)c->connections;
    config.alloc = &t->allocator;
    config.read_timeout_ms = (int)c->read_timeout_ms;
    config.body_timeout_ms = (int)c->read_timeout_ms;
    config.header_timeout_ms = (int)c->read_timeout_ms;
    config.max_body_size = c->body_bytes;
    config.stream_capacity = c->output_bytes;
    config.suspended_hangup = KL_HTTP_SUSPEND_HANGUP_CANCEL;
    if (kl_http_server_init(&t->server, &config)) {
        ifn_keel_destroy(&t);
        return IFN_TRANSPORT_ERROR;
    }
    t->initialized = true;
    for (size_t i = 0; i < c->route_count; i++)
        if (kl_http_server_route(&t->server, c->routes[i].method, c->routes[i].path,
                                 ifn_keel_request, t, ifn_keel_body_create)) {
            ifn_keel_destroy(&t);
            return IFN_TRANSPORT_ERROR;
        }
    if (kl_wakeup_open(&t->wakeup) ||
        kl_watcher_add(kl_http_server_event_ctx(&t->server), t->wakeup.rd, KL_EVENT_READ,
                       ifn_keel_wake_event, t)) {
        ifn_keel_destroy(&t);
        return IFN_TRANSPORT_ERROR;
    }
    t->watching = true;
    t->timer = kl_timer_add(kl_http_server_event_ctx(&t->server), c->tick_ms, ifn_keel_tick, t);
    if (t->timer < 0) {
        ifn_keel_destroy(&t);
        return IFN_TRANSPORT_ERROR;
    }
    *out = t;
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_keel_run(ifn_transport *t) {
    if (!t || t->running)
        return IFN_TRANSPORT_INVALID;
    t->running = true;
    int status = kl_http_server_run(&t->server);
    t->running = false;
    return status || t->failed ? IFN_TRANSPORT_ERROR : IFN_TRANSPORT_OK;
}

static uint16_t ifn_keel_port(const ifn_transport *t) {
    return t ? (uint16_t)kl_http_server_bound_port(&t->server) : 0;
}

static int ifn_keel_wake(ifn_transport *t) {
    if (!t)
        return -1;
    kl_wakeup_signal(&t->wakeup);
    return 0;
}

static ifn_transport_status ifn_keel_begin(ifn_transport *t, ifn_transport_id id, unsigned status,
                                           const char *type, const ifn_transport_header *headers,
                                           size_t count) {
    ifn_keel_response *r = ifn_keel_lookup(t, id);
    if (!r)
        return IFN_TRANSPORT_CLOSED;
    if (r->begun || status < 200 || status > 599 || !type || count > 16 || (count && !headers))
        return IFN_TRANSPORT_INVALID;
    kl_http_response_status(r->response, (int)status);
    if (kl_http_response_header(r->response, "Content-Type", type))
        return IFN_TRANSPORT_ERROR;
    for (size_t i = 0; i < count; i++) {
        if (!headers[i].name || !headers[i].value || strlen(headers[i].name) > 128 ||
            strlen(headers[i].value) > 1024 ||
            kl_http_response_header(r->response, headers[i].name, headers[i].value))
            return IFN_TRANSPORT_ERROR;
    }
    KlHttpResponseWriteFn writer;
    void *context;
    if (kl_http_response_begin_stream(r->response, (int)status, &writer, &context))
        return IFN_TRANSPORT_ERROR;
    r->accepted_wire = kl_http_response_stream_pending(r->response);
    r->begun = true;
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_keel_write(ifn_transport *t, ifn_transport_id id, const void *data,
                                           size_t bytes) {
    ifn_keel_response *r = ifn_keel_lookup(t, id);
    if (!r)
        return IFN_TRANSPORT_CLOSED;
    if (!r->begun || r->finishing || (!data && bytes))
        return IFN_TRANSPORT_INVALID;
    KlHttpStreamStatus status = kl_http_response_stream_try_write(r->response, data, bytes);
    if (status == KL_HTTP_STREAM_ACCEPTED) {
        if (bytes && !r->response->head_request) {
            size_t digits = 1, size = bytes;
            while (size >= 16) {
                digits++;
                size >>= 4;
            }
            r->accepted_wire += bytes + digits + 4; /* HTTP/1.1 chunk size + CRLFs */
        }
        return IFN_TRANSPORT_OK;
    }
    if (status == KL_HTTP_STREAM_WOULD_BLOCK) {
        if (kl_http_response_stream_on_writable(r->response, ifn_keel_writable, r))
            return IFN_TRANSPORT_ERROR;
        return IFN_TRANSPORT_BLOCKED;
    }
    if (status == KL_HTTP_STREAM_TOO_LARGE)
        return IFN_TRANSPORT_LIMIT;
    return status == KL_HTTP_STREAM_CLOSED ? IFN_TRANSPORT_CLOSED : IFN_TRANSPORT_ERROR;
}

static ifn_transport_status ifn_keel_finish(ifn_transport *t, ifn_transport_id id) {
    ifn_keel_response *r = ifn_keel_lookup(t, id);
    if (!r)
        return IFN_TRANSPORT_CLOSED;
    if (!r->begun)
        return IFN_TRANSPORT_INVALID;
    r->finishing = true;
    return IFN_TRANSPORT_OK;
}

static uint64_t ifn_keel_progress_bytes(ifn_transport *t, ifn_transport_id id) {
    ifn_keel_response *r = ifn_keel_lookup(t, id);
    if (!r || !r->begun)
        return 0;
    size_t pending = kl_http_response_stream_pending(r->response);
    return r->accepted_wire >= pending ? r->accepted_wire - pending : 0;
}

static size_t ifn_keel_pending(ifn_transport *t, ifn_transport_id id) {
    ifn_keel_response *r = ifn_keel_lookup(t, id);
    return r && r->begun ? kl_http_response_stream_pending(r->response) : 0;
}

static ifn_transport_status ifn_keel_abort(ifn_transport *t, ifn_transport_id id) {
    ifn_keel_response *r = ifn_keel_lookup(t, id);
    if (!r)
        return IFN_TRANSPORT_CLOSED;
    kl_async_cancel(&t->server, &r->operation);
    return IFN_TRANSPORT_OK;
}

static void ifn_keel_stop(ifn_transport *t) {
    if (t) {
        t->stopped = true;
        kl_http_server_stop(&t->server);
    }
}

const ifn_transport_api_v1 *ifn_transport_keel_api(void) {
    static const ifn_transport_api_v1 api = {.struct_size = sizeof api,
                                             .major = 1,
                                             .minor = 1,
                                             .backend = "artalis.keel",
                                             .version = "3.6.4",
                                             .create = ifn_keel_create,
                                             .run = ifn_keel_run,
                                             .port = ifn_keel_port,
                                             .wake = ifn_keel_wake,
                                             .begin = ifn_keel_begin,
                                             .write = ifn_keel_write,
                                             .finish = ifn_keel_finish,
                                             .progress = ifn_keel_progress_bytes,
                                             .pending = ifn_keel_pending,
                                             .abort_response = ifn_keel_abort,
                                             .stop = ifn_keel_stop,
                                             .destroy = ifn_keel_destroy};
    return &api;
}
