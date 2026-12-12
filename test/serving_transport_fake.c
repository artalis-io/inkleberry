/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Alternative transport, deliberately linked without Keel. */
#include "serving_provider.h"
#include <serving/ifn_http.h>

enum {
    IFN_FAKE_NORMAL,
    IFN_FAKE_BLOCK_ONCE,
    IFN_FAKE_PARTIAL_ERROR,
    IFN_FAKE_BLOCK_FOREVER,
    IFN_FAKE_ACCEPT_WITHOUT_DRAIN,
    IFN_FAKE_BEGIN_PARTIAL_ERROR,
    IFN_FAKE_DEFERRED_ABORT,
    IFN_FAKE_STALLED_ERROR_REPLY
};

/* Accepted bytes never drain, and an abort's close arrives later. */
static bool ifn_fake_held(unsigned mode) {
    return mode == IFN_FAKE_ACCEPT_WITHOUT_DRAIN || mode == IFN_FAKE_DEFERRED_ABORT ||
           mode == IFN_FAKE_STALLED_ERROR_REPLY;
}

static bool ifn_fake_deferred(unsigned mode) {
    return mode == IFN_FAKE_DEFERRED_ABORT || mode == IFN_FAKE_STALLED_ERROR_REPLY;
}

struct ifn_transport {
    ifn_transport_config config;
    bool live, begun, finishing, closed, stopped, blocked, retried, failed;
    unsigned mode, writes, aborts, abort_ticks, status;
    size_t bytes, refused_bytes;
    uint64_t progress;
    char output[16384], refused[16384];
};

static unsigned ifn_fake_mode;
static ifn_http_server *ifn_fake_server;
static ifn_transport *ifn_fake_network;

static ifn_transport_id ifn_fake_id(void) {
    return (ifn_transport_id){0, 7};
}

static bool ifn_fake_valid(ifn_transport *t, ifn_transport_id id) {
    return t->live && id.slot == 0 && id.generation == 7;
}

static ifn_transport_status ifn_fake_create(const ifn_transport_config *c, ifn_transport **out) {
    *out = c->allocator.allocate(c->allocator.context, sizeof **out);
    assert(*out);
    memset(*out, 0, sizeof **out);
    (*out)->config = *c;
    (*out)->live = true;
    (*out)->mode = ifn_fake_mode;
    ifn_fake_network = *out;
    return IFN_TRANSPORT_OK;
}

static void ifn_fake_closed(ifn_transport *t, int completed) {
    assert(!t->closed);
    t->closed = true;
    t->live = false;
    t->config.callbacks.closed(t->config.callbacks.context, ifn_fake_id(), completed);
}

static ifn_transport_status ifn_fake_run(ifn_transport *t) {
    static const char body[] =
        "{\"model\":\"mini\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":"
        "true,\"stream_options\":{\"include_usage\":true}}";
    ifn_transport_request request = {0};
    request.method = (ifn_infer_bytes){"POST", 4};
    request.path = (ifn_infer_bytes){"/v1/chat/completions", 20};
    request.content_type = (ifn_infer_bytes){"application/json", 16};
    request.body = (ifn_infer_bytes){body, sizeof body - 1};
    request.started_ns = t->config.now_ns(t->config.clock_context);
    t->config.callbacks.request(t->config.callbacks.context, ifn_fake_id(), &request);
    for (unsigned i = 0; i < 100 && !t->stopped; i++) {
        ifn_serving_test *test = ifn_serving_test_current;
        atomic_fetch_add(&test->now, UINT64_C(50000000));
        if (t->finishing && !t->closed && !ifn_fake_held(t->mode))
            ifn_fake_closed(t, 1);
        /* The abort's close arrives several stall periods later. */
        if (t->aborts && !t->closed && ++t->abort_ticks == 20)
            ifn_fake_closed(t, 0);
        if (t->blocked && t->live)
            t->config.callbacks.writable(t->config.callbacks.context, ifn_fake_id());
        t->config.callbacks.tick(t->config.callbacks.context);
        if (t->closed)
            ifn_http_stop(ifn_fake_server);
    }
    assert(t->stopped && t->closed);
    if (t->mode == IFN_FAKE_NORMAL || t->mode == IFN_FAKE_BLOCK_ONCE) {
        assert(strstr(t->output, "data: [DONE]\n\n"));
        assert(!strstr(strstr(t->output, "[DONE]") + 6, "[DONE]"));
        assert(!t->aborts);
    } else
        assert(t->aborts == 1);
    if (t->mode == IFN_FAKE_BLOCK_ONCE)
        assert(t->retried);
    if (t->mode == IFN_FAKE_PARTIAL_ERROR)
        assert(t->writes == 1 && t->bytes == 3 && !strstr(t->output, "[DONE]"));
    if (t->mode == IFN_FAKE_BEGIN_PARTIAL_ERROR)
        assert(t->writes == 0 && t->bytes == 3);
    if (t->mode == IFN_FAKE_BLOCK_FOREVER)
        assert(t->bytes == 0 && t->writes < 10);
    /* A stalled error reply is aborted once; a stalled abort is not repeated. */
    assert(t->mode == IFN_FAKE_STALLED_ERROR_REPLY ? t->status == 503 : t->status == 200);
    return IFN_TRANSPORT_OK;
}

static uint16_t ifn_fake_port(const ifn_transport *t) {
    (void)t;
    return 12345;
}

static int ifn_fake_wake(ifn_transport *t) {
    (void)t;
    return 0;
}

static ifn_transport_status ifn_fake_begin(ifn_transport *t, ifn_transport_id id, unsigned status,
                                           const char *type, const ifn_transport_header *headers,
                                           size_t count) {
    (void)type;
    (void)headers;
    (void)count;
    if (!ifn_fake_valid(t, id))
        return IFN_TRANSPORT_CLOSED;
    assert(!t->begun);
    t->status = status;
    t->begun = true;
    if (t->mode == IFN_FAKE_BEGIN_PARTIAL_ERROR) {
        assert(!t->failed);
        memcpy(t->output, "HTT", 3);
        t->bytes = 3;
        t->failed = true;
        return IFN_TRANSPORT_ERROR;
    }
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_fake_write(ifn_transport *t, ifn_transport_id id, const void *data,
                                           size_t bytes) {
    if (!ifn_fake_valid(t, id))
        return IFN_TRANSPORT_CLOSED;
    assert(t->begun && !t->failed);
    t->writes++;
    if (t->mode == IFN_FAKE_BLOCK_FOREVER) {
        t->blocked = true;
        return IFN_TRANSPORT_BLOCKED;
    }
    if (t->mode == IFN_FAKE_BLOCK_ONCE && !t->blocked) {
        assert(bytes < sizeof t->refused);
        memcpy(t->refused, data, bytes);
        t->refused_bytes = bytes;
        t->blocked = true;
        return IFN_TRANSPORT_BLOCKED;
    }
    if (t->mode == IFN_FAKE_BLOCK_ONCE && !t->retried) {
        assert(bytes == t->refused_bytes && !memcmp(data, t->refused, bytes));
        t->retried = true;
    }
    if (t->mode == IFN_FAKE_PARTIAL_ERROR) {
        memcpy(t->output, data, 3);
        t->bytes = 3;
        t->failed = true;
        return IFN_TRANSPORT_ERROR;
    }
    assert(bytes < sizeof t->output - t->bytes);
    memcpy(t->output + t->bytes, data, bytes);
    t->bytes += bytes;
    if (!ifn_fake_held(t->mode))
        t->progress += bytes;
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_fake_finish(ifn_transport *t, ifn_transport_id id) {
    if (!ifn_fake_valid(t, id))
        return IFN_TRANSPORT_CLOSED;
    t->finishing = true;
    return IFN_TRANSPORT_OK;
}

static uint64_t ifn_fake_progress(ifn_transport *t, ifn_transport_id id) {
    return ifn_fake_valid(t, id) ? t->progress : 0;
}

static size_t ifn_fake_pending(ifn_transport *t, ifn_transport_id id) {
    return ifn_fake_valid(t, id) && ifn_fake_held(t->mode) ? t->bytes : 0;
}

static ifn_transport_status ifn_fake_abort(ifn_transport *t, ifn_transport_id id) {
    if (!ifn_fake_valid(t, id))
        return IFN_TRANSPORT_CLOSED;
    t->aborts++;
    if (!ifn_fake_deferred(t->mode))
        ifn_fake_closed(t, 0);
    return IFN_TRANSPORT_OK;
}

static void ifn_fake_stop(ifn_transport *t) {
    t->stopped = true;
}

static void ifn_fake_destroy(ifn_transport **p) {
    ifn_transport *t = *p;
    if (t)
        t->config.allocator.release(t->config.allocator.context, t);
    *p = NULL;
    ifn_fake_network = NULL;
}

static const ifn_transport_api_v1 ifn_fake_api = {.struct_size = sizeof(ifn_transport_api_v1),
                                                  .major = 1,
                                                  .backend = "alternative.test",
                                                  .version = "1",
                                                  .create = ifn_fake_create,
                                                  .run = ifn_fake_run,
                                                  .port = ifn_fake_port,
                                                  .wake = ifn_fake_wake,
                                                  .begin = ifn_fake_begin,
                                                  .write = ifn_fake_write,
                                                  .finish = ifn_fake_finish,
                                                  .progress = ifn_fake_progress,
                                                  .pending = ifn_fake_pending,
                                                  .abort_response = ifn_fake_abort,
                                                  .stop = ifn_fake_stop,
                                                  .destroy = ifn_fake_destroy};

static void ifn_fake_dispatch(void *context) {
    ifn_serving_test *t = context;
    (void)ifn_serving_worker_step(t->server);
}

static ifn_status ifn_fake_image_create(const ifn_tool_codec *codec, ifn_infer_allocator allocator,
                                        ifn_infer_bytes body, uint32_t flags, uint64_t limit,
                                        ifn_tool_turn **turn, size_t *owned) {
    (void)codec;
    (void)allocator;
    (void)body;
    (void)flags;
    (void)limit;
    (void)turn;
    (void)owned;
    return IFN_UNSUPPORTED;
}

static ifn_status ifn_fake_image_decode(ifn_tool_turn *turn) {
    (void)turn;
    return IFN_UNSUPPORTED;
}

static ifn_status ifn_fake_image_extensions(ifn_tool_turn *turn, ifn_infer_array *extensions) {
    (void)turn;
    (void)extensions;
    return IFN_UNSUPPORTED;
}

int main(void) {
    for (ifn_fake_mode = 0; ifn_fake_mode < 8; ifn_fake_mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        if (ifn_fake_mode == IFN_FAKE_STALLED_ERROR_REPLY)
            t.run_fail = IFN_GPU_ERROR; /* answered by an error reply before headers */
        ifn_http_config config = {0};
        config.struct_size = sizeof config;
        config.serving = ifn_serving_test_config(&t);
        config.serving.queue_wait_ns = UINT64_C(1000000000);
        config.serving.max_envelope_bytes = 65536;
        config.serving.event_bytes = 4096;
        config.serving.ring_slots = 16;
        config.transport.struct_size = sizeof config.transport;
        config.transport.output_bytes = 131072;
        config.transport.body_bytes = 65536;
        config.request_defaults = (ifn_infer_request_config_v1){0};
        IFN_INFER_INIT(config.request_defaults);
        config.request_defaults.output_kind = IFN_OUTPUT_TEXT;
        config.request_defaults.max_event_bytes = 4096;
        config.request_defaults.max_output_tokens = 128;
        config.request_defaults.output_flags = IFN_INFER_OUTPUT_REASONING;
        config.network = &ifn_fake_api;
        config.model_alias = "mini";
        config.answer_bytes = 4096;
        config.deadline_ns = UINT64_C(2000000000);
        config.stall_ns = UINT64_C(200000000);
        config.shutdown_ns = UINT64_C(2000000000);
        config.dispatch = ifn_fake_dispatch;
        config.worker_context = &t;
        config.serving.prefix_cache = 1;
        assert(ifn_http_create(&config, &ifn_fake_server) == IFN_SERVING_INVALID);
        assert(!ifn_fake_server); /* no verified identity policy */
        config.serving.prefix_cache = 0;
        const ifn_tool_image_api images = {sizeof images, NULL, ifn_fake_image_create,
                                           ifn_fake_image_decode, ifn_fake_image_extensions};
        config.images = &images;
        config.image_tokens = 512;
        assert(ifn_http_create(&config, &ifn_fake_server) == IFN_SERVING_INVALID);
        assert(!ifn_fake_server);
        config.images = NULL;
        config.image_tokens = 0;
        assert(ifn_http_create(&config, &ifn_fake_server) == IFN_SERVING_OK);
        t.server = ifn_http_core(ifn_fake_server);
        assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
               IFN_SERVING_OK);
        /* The GPU failure leaves the session unusable: once its response is
         * retired the loop ends with a failure, so the process is replaced. */
        bool unusable = ifn_fake_mode == IFN_FAKE_STALLED_ERROR_REPLY;
        assert(ifn_http_run(ifn_fake_server) ==
               (unusable ? IFN_SERVING_PROVIDER_ERROR : IFN_SERVING_OK));
        assert(ifn_http_unusable(ifn_fake_server) == unusable);
        assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
        assert(ifn_http_destroy(&ifn_fake_server) == IFN_SERVING_OK);
        t.server = NULL;
        ifn_serving_test_end(&t);
    }
    puts("alternative transport: protocol works without Keel; atomic block/retry, partial-error no "
         "replay, stalled producers, draining responses, once-only deferred aborts and stalled "
         "error replies passed");
    return 0;
}
