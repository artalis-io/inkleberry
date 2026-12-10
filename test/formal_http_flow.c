/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real HTTP coordinator and public provider with a deterministic two-client
 * transport. No Keel, sockets or native engine. Private frame setup is confined
 * to --export; ordinary scenarios admit real JSON through transport callbacks. */
#include "serving_provider.h"
#include "../src/serving/http/server.c"

typedef struct {
    uint64_t generation, progress;
    bool live, begun, finishing, blocked, partial, defer_abort;
    unsigned writes, aborts, finishes, expected_status;
    char output[16384], refused[16384];
    size_t bytes, refused_bytes;
} ifn_flow_client;

struct ifn_transport {
    ifn_transport_config config;
    ifn_flow_client clients[2];
    ifn_http_server *server;
    unsigned dispatches, finished;
    bool stopped, export_mode;
    ifn_transport_status export_status;
};

static ifn_transport *ifn_flow_network;
static ifn_status ifn_flow_worker_status;

static ifn_transport_id ifn_flow_id(unsigned slot) {
    return (ifn_transport_id){slot, ifn_flow_network->clients[slot].generation};
}

static ifn_flow_client *ifn_flow_lookup(ifn_transport *t, ifn_transport_id id) {
    assert(id.slot < 2 && t->clients[id.slot].live &&
           id.generation == t->clients[id.slot].generation);
    return &t->clients[id.slot];
}

static ifn_transport_status ifn_flow_create(const ifn_transport_config *c, ifn_transport **out) {
    *out = c->allocator.allocate(c->allocator.context, sizeof **out);
    assert(*out);
    memset(*out, 0, sizeof **out);
    (*out)->config = *c;
    for (unsigned i = 0; i < 2; i++) {
        (*out)->clients[i].live = true;
        (*out)->clients[i].generation = 7 + i;
    }
    ifn_flow_network = *out;
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_flow_run(ifn_transport *t) {
    (void)t;
    return IFN_TRANSPORT_OK;
}

static uint16_t ifn_flow_port(const ifn_transport *t) {
    (void)t;
    return 12345;
}

static int ifn_flow_wake(ifn_transport *t) {
    (void)t; /* schedules are advanced explicitly, never reenter synchronously */
    return 0;
}

static void ifn_flow_close(unsigned slot, int completed) {
    ifn_transport *t = ifn_flow_network;
    ifn_transport_id id = ifn_flow_id(slot);
    ifn_flow_lookup(t, id)->live = false; /* invalidate before the callback */
    t->config.callbacks.closed(t->config.callbacks.context, id, completed);
}

static ifn_transport_status ifn_flow_begin(ifn_transport *t, ifn_transport_id id, unsigned status,
                                           const char *type, const ifn_transport_header *headers,
                                           size_t count) {
    (void)type;
    (void)headers;
    (void)count;
    ifn_flow_client *c = ifn_flow_lookup(t, id);
    /* Export mode records decisions for its oracle; any reply status is data. */
    assert((t->export_mode || status == (c->expected_status ? c->expected_status : 200)) &&
           !c->begun);
    c->begun = true;
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_flow_write(ifn_transport *t, ifn_transport_id id, const void *data,
                                           size_t bytes) {
    ifn_flow_client *c = ifn_flow_lookup(t, id);
    assert(c->begun);
    c->writes++;
    if (t->export_mode)
        return t->export_status;
    if (c->partial) {
        assert(c->writes == 1 && bytes >= 3);
        memcpy(c->output, data, 3);
        c->bytes = 3;
        return IFN_TRANSPORT_ERROR;
    }
    if (c->refused_bytes)
        assert(c->refused_bytes == bytes && !memcmp(c->refused, data, bytes));
    if (c->blocked) {
        assert(bytes <= sizeof c->refused);
        memcpy(c->refused, data, bytes);
        c->refused_bytes = bytes;
        return IFN_TRANSPORT_BLOCKED;
    }
    c->refused_bytes = 0;
    assert(bytes < sizeof c->output - c->bytes);
    memcpy(c->output + c->bytes, data, bytes);
    c->bytes += bytes;
    c->progress += bytes;
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_flow_finish(ifn_transport *t, ifn_transport_id id) {
    ifn_flow_client *c = ifn_flow_lookup(t, id);
    assert(!c->finishing);
    c->finishes++;
    c->finishing = true;
    return IFN_TRANSPORT_OK;
}

static uint64_t ifn_flow_progress(ifn_transport *t, ifn_transport_id id) {
    return ifn_flow_lookup(t, id)->progress;
}

static size_t ifn_flow_pending(ifn_transport *t, ifn_transport_id id) {
    (void)ifn_flow_lookup(t, id);
    return 0;
}

static ifn_transport_status ifn_flow_abort(ifn_transport *t, ifn_transport_id id) {
    ifn_flow_client *c = ifn_flow_lookup(t, id);
    c->aborts++;
    assert(c->aborts == 1);
    if (!c->defer_abort)
        ifn_flow_close(id.slot, 0); /* allowed synchronous closed reentry */
    return IFN_TRANSPORT_OK;
}

static void ifn_flow_stop(ifn_transport *t) {
    t->stopped = true;
}

static void ifn_flow_destroy(ifn_transport **p) {
    ifn_transport *t = *p;
    t->config.allocator.release(t->config.allocator.context, t);
    *p = NULL;
    ifn_flow_network = NULL;
}

static const ifn_transport_api_v1 ifn_flow_api = {.struct_size = sizeof(ifn_transport_api_v1),
                                                  .major = 1,
                                                  .backend = "lifecycle.test",
                                                  .version = "1",
                                                  .create = ifn_flow_create,
                                                  .run = ifn_flow_run,
                                                  .port = ifn_flow_port,
                                                  .wake = ifn_flow_wake,
                                                  .begin = ifn_flow_begin,
                                                  .write = ifn_flow_write,
                                                  .finish = ifn_flow_finish,
                                                  .progress = ifn_flow_progress,
                                                  .pending = ifn_flow_pending,
                                                  .abort_response = ifn_flow_abort,
                                                  .stop = ifn_flow_stop,
                                                  .destroy = ifn_flow_destroy};

static void ifn_flow_dispatch(void *context) {
    (void)context;
    ifn_flow_network->dispatches++;
}

static int ifn_flow_observe(void *context, const ifn_http_observation *o) {
    (void)context;
    if (o->event == IFN_HTTP_FINISHED) {
        assert(o->cleanup_complete);
        assert(o->response_complete || o->outcome != IFN_HTTP_COMPLETED);
        ifn_flow_network->finished++;
    }
    return 0;
}

static void ifn_flow_start_with_api(ifn_serving_test *t, const ifn_transport_api_v1 *api) {
    ifn_serving_test_init(t);
    ifn_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = ifn_serving_test_config(t);
    c.serving.queue_wait_ns = UINT64_C(1000000000);
    c.serving.max_envelope_bytes = 65536;
    c.serving.event_bytes = 4096;
    c.serving.ring_slots = 64;
    c.transport.struct_size = sizeof c.transport;
    c.transport.output_bytes = 131072;
    c.transport.body_bytes = 65536;
    IFN_INFER_INIT(c.request_defaults);
    c.request_defaults.output_kind = IFN_OUTPUT_TEXT;
    c.request_defaults.max_event_bytes = 4096;
    c.request_defaults.max_output_tokens = 128;
    c.request_defaults.output_flags = IFN_INFER_OUTPUT_REASONING;
    c.network = api;
    c.model_alias = "mini";
    c.answer_bytes = 4096;
    c.deadline_ns = c.shutdown_ns = UINT64_C(2000000000);
    c.stall_ns = UINT64_C(200000000);
    c.dispatch = ifn_flow_dispatch;
    c.worker_context = t;
    c.observe = ifn_flow_observe;
    ifn_http_server *server = NULL;
    assert(ifn_http_create(&c, &server) == IFN_SERVING_OK);
    ifn_flow_network->server = server;
    t->server = ifn_http_core(server);
    assert(ifn_serving_worker_bind(t->server, &ifn_serving_test_api, &t->model, &t->session) ==
           IFN_SERVING_OK);
}

static void ifn_flow_start(ifn_serving_test *t) {
    ifn_flow_start_with_api(t, &ifn_flow_api);
}

static void ifn_flow_tick(void) {
    ifn_transport *t = ifn_flow_network;
    t->config.callbacks.tick(t->config.callbacks.context);
}

static void ifn_flow_request(unsigned slot) {
    static const char body[] = "{\"model\":\"mini\",\"messages\":[{\"role\":\"user\","
                               "\"content\":\"hello\"}],\"stream\":true}";
    ifn_transport_request q = {0};
    q.method = (ifn_infer_bytes){"POST", 4};
    q.path = (ifn_infer_bytes){"/v1/chat/completions", 20};
    q.content_type = (ifn_infer_bytes){"application/json", 16};
    q.body = (ifn_infer_bytes){body, sizeof body - 1};
    q.started_ns = atomic_load(&ifn_serving_test_current->now);
    ifn_flow_network->config.callbacks.request(ifn_flow_network->config.callbacks.context,
                                               ifn_flow_id(slot), &q);
}

static void ifn_flow_end(ifn_serving_test *t) {
    ifn_http_server *s = ifn_flow_network->server;
    assert(ifn_serving_worker_unbind(t->server) == IFN_SERVING_OK);
    assert(ifn_http_destroy(&s) == IFN_SERVING_OK);
    t->server = NULL;
    ifn_serving_test_end(t);
}

static unsigned ifn_flow_occurrences(const char *text, const char *part) {
    unsigned count = 0;
    while ((text = strstr(text, part)) != NULL) {
        count++;
        text += strlen(part);
    }
    return count;
}

static void ifn_flow_stream(const ifn_flow_client *c, unsigned events) {
    assert(c->finishes == 1 && !c->aborts);
    assert(ifn_flow_occurrences(c->output, "data: [DONE]\n\n") == 1);
    assert(ifn_flow_occurrences(c->output, "\"role\":\"assistant\"") == 1);
    assert(ifn_flow_occurrences(c->output, "\"content\":\"\xc3\xa9\"") == (events + 1) / 2);
    assert(ifn_flow_occurrences(c->output, "\"reasoning_content\":\"\xc3\xa9\"") == events / 2);
    const char *cursor = strstr(c->output, "\"role\":\"assistant\"");
    assert(cursor);
    for (unsigned i = 0; i < events; i++) {
        cursor = strstr(cursor,
                        i & 1 ? "\"reasoning_content\":\"\xc3\xa9\"" : "\"content\":\"\xc3\xa9\"");
        assert(cursor);
        cursor++;
    }
    assert(strstr(cursor, "data: [DONE]\n\n"));
}

static void ifn_flow_two_clients(unsigned failure) {
    bool partial = failure != 0;
    ifn_serving_test t;
    ifn_flow_start(&t);
    ifn_transport *n = ifn_flow_network;
    n->clients[0].blocked = !partial;
    n->clients[0].partial = partial;
    n->clients[0].defer_abort = failure == 2;
    ifn_flow_request(0);
    ifn_flow_request(1);
    assert(n->dispatches == 1);
    ifn_serving_test_step(&t);
    ifn_flow_tick();
    assert(n->dispatches == 2);
    ifn_serving_test_step(&t);
    for (unsigned i = 0; i < 4; i++) {
        unsigned before = n->clients[0].writes;
        ifn_flow_tick();
        assert(n->clients[0].writes <= before + 1); /* blocked client yields */
    }
    ifn_flow_stream(&n->clients[1], t.events);
    ifn_flow_close(1, 1);
    ifn_flow_tick();
    assert(n->finished >= 1 && n->clients[0].finishes == 0);
    if (partial) {
        assert(n->clients[0].writes == 1 && n->clients[0].bytes == 3 && n->clients[0].aborts == 1);
        if (failure == 2) {
            assert(n->clients[0].live && n->finished == 1);
            ifn_http_job *j = ifn_http_lookup(n->server, ifn_flow_id(0));
            assert(j && j->finishing && !j->closed);
            n->config.callbacks.writable(n->config.callbacks.context, ifn_flow_id(0));
            assert(n->clients[0].writes == 1 && n->clients[0].aborts == 1);
            ifn_flow_close(0, 0);
        }

    } else {
        assert(n->clients[0].bytes == 0 && n->clients[0].refused_bytes);
        n->clients[0].blocked = false;
        n->config.callbacks.writable(n->config.callbacks.context, ifn_flow_id(0));
        ifn_flow_stream(&n->clients[0], t.events);
        ifn_flow_close(0, 1);
    }
    ifn_flow_tick();
    assert(n->finished == 2);
    ifn_flow_end(&t);
}

/* More output than a single 16-batch visit can drain: yield, then resume. */
static void ifn_flow_budget(void) {
    ifn_serving_test t;
    ifn_flow_start(&t);
    t.events = 32;
    ifn_transport *n = ifn_flow_network;
    ifn_flow_request(0);
    ifn_serving_test_step(&t);
    ifn_flow_tick();
    assert(n->clients[0].writes > 0 && !n->clients[0].finishing);
    for (unsigned turns = 0; !n->clients[0].finishing; turns++) {
        assert(turns < 16);
        unsigned before = n->clients[0].writes;
        ifn_flow_tick();
        assert(n->clients[0].writes <= before + 16);
    }
    ifn_flow_stream(&n->clients[0], t.events);
    ifn_flow_close(0, 1);
    ifn_flow_tick();
    assert(n->finished == 1);
    ifn_flow_end(&t);
}

static void *ifn_flow_worker(void *context) {
    ifn_serving_test *t = context;
    ifn_flow_worker_status = ifn_serving_worker_step(t->server);
    return NULL;
}

static void ifn_flow_disconnect(unsigned pause, unsigned failures) {
    ifn_serving_test t;
    ifn_flow_start(&t);
    t.pause = pause;
    t.close_fail = failures;
    ifn_transport *n = ifn_flow_network;
    ifn_flow_request(0);
    pthread_t worker;
    assert(!pthread_create(&worker, NULL, ifn_flow_worker, &t));
    ifn_serving_test_wait(&t, pause);
    size_t live = t.live, bytes = t.bytes;
    ifn_transport_id old = ifn_flow_id(0);
    ifn_flow_close(0, 0);
    ifn_flow_tick();
    n->config.callbacks.closed(n->config.callbacks.context, old, 0); /* duplicate */
    n->config.callbacks.writable(n->config.callbacks.context, old);
    assert(t.live == live && t.bytes == bytes && n->finished == 0);
    assert(!n->clients[0].writes); /* no write to a disconnected ID */
    ifn_serving_test_release(&t, pause);
    assert(!pthread_join(worker, NULL));
    assert(ifn_flow_worker_status == (failures ? IFN_SERVING_PROVIDER_ERROR : IFN_SERVING_OK));
    ifn_flow_tick();
    if (failures) {
        assert(t.live == live && t.bytes == bytes && !n->finished);
        assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
        ifn_flow_tick();
    }
    assert(n->finished == 1 && t.live < live && !n->clients[0].writes);
    assert(atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 1 + failures);
    if (pause == IFN_TEST_RUN)
        assert(atomic_load(&t.cancels) >= 1);
    ifn_flow_end(&t);
}

static void ifn_flow_reuse(void) {
    ifn_serving_test t;
    ifn_flow_start(&t);
    ifn_transport *n = ifn_flow_network;
    ifn_transport_id old = ifn_flow_id(0);
    ifn_flow_request(0);
    ifn_serving_test_step(&t);
    ifn_flow_tick();
    ifn_flow_close(0, 1);
    ifn_flow_tick();
    assert(n->finished == 1);
    memset(&n->clients[0], 0, sizeof n->clients[0]);
    n->clients[0].generation = old.generation + 1;
    n->clients[0].live = true;
    ifn_flow_request(0);
    n->config.callbacks.closed(n->config.callbacks.context, old, 0);
    n->config.callbacks.writable(n->config.callbacks.context, old);
    assert(!ifn_http_lookup(n->server, ifn_flow_id(0))->closed);
    ifn_serving_test_step(&t);
    ifn_flow_tick();
    ifn_flow_stream(&n->clients[0], t.events);
    ifn_flow_close(0, 1);
    ifn_flow_tick();
    assert(n->finished == 2);
    ifn_flow_end(&t);
}

static void ifn_flow_export(void) {
    static const unsigned statuses[] = {0, 1, 2, 3, 4, 5, 99};
    printf(
        "{\"statuses\":[0,1,2,3,4,5,99],\"domain\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13],\"rows\":[");
    for (unsigned index = 0; index < 14; index++) {
        ifn_serving_test t;
        ifn_flow_start(&t);
        ifn_transport *n = ifn_flow_network;
        ifn_flow_request(0);
        ifn_http_job *j = ifn_http_lookup(n->server, ifn_flow_id(0));
        assert(j);
        j->frame[0] = 'x';
        j->frame_bytes = 1;
        j->terminal = (index & 1) != 0;
        j->begun = n->clients[0].begun = true;
        n->export_mode = true;
        n->export_status = statuses[index / 2];
        ifn_flow_tick();
        printf("%s[%u,%u,%u,%u,%u]", index ? "," : "", index, j->frame_bytes != 0,
               n->clients[0].finishes, n->clients[0].aborts, n->clients[0].writes);
        if (n->clients[0].live)
            ifn_flow_close(0, 0);
        ifn_flow_tick();
        assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
        ifn_flow_tick();
        ifn_flow_end(&t);
    }
    puts("]}");
}

static int ifn_flow_suite(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        ifn_flow_export();
        return 0;
    }
    assert(argc == 1);
    ifn_flow_budget();
    ifn_flow_two_clients(0);
    ifn_flow_two_clients(1);
    ifn_flow_two_clients(2);
    ifn_flow_disconnect(IFN_TEST_RUN, 0);
    ifn_flow_disconnect(IFN_TEST_CLOSE, 1);
    ifn_flow_reuse();
    puts("HTTP flow: two-client bounded progress, lossless retry, no partial-error replay, "
         "disconnect/cleanup and stale-generation schedules passed");
    return 0;
}

#ifndef IFN_TEST_FLOW_EMBED
int main(int argc, char **argv) {
    return ifn_flow_suite(argc, argv);
}
#endif
