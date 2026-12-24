/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "serving_provider.h"
#include <serving/ifn_http.h>
#include <serving/ifn_transport_keel.h>
#include <fcntl.h>

static size_t ifn_http_test_descriptors(void) {
    size_t count = 0;
    for (int fd = 0; fd < 256; fd++)
        if (fcntl(fd, F_GETFD) != -1)
            count++;
    return count;
}

static void ifn_http_test_no_dispatch(void *context) {
    (void)context;
    assert(0);
}

static size_t ifn_http_test_oom(size_t fail) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.fail_at = fail;
    ifn_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = ifn_serving_test_config(&t);
    c.request_defaults = (ifn_infer_request_config_v1){0};
    IFN_INFER_INIT(c.request_defaults);
    c.request_defaults.output_kind = IFN_OUTPUT_TEXT;
    c.request_defaults.max_event_bytes = 8;
    c.request_defaults.max_output_tokens = 8;
    c.network = ifn_transport_keel_api();
    c.model_alias = "test";
    c.answer_bytes = 1024;
    c.deadline_ns = c.stall_ns = c.shutdown_ns = 1000000000;
    c.dispatch = ifn_http_test_no_dispatch;
    c.transport.struct_size = sizeof c.transport;
    c.transport.bind_address = "127.0.0.1";
    c.transport.connections = 4;
    c.transport.read_timeout_ms = 1000;
    c.transport.request_timeout_ms = 2000;
    c.transport.tick_ms = 5;
    c.transport.body_bytes = 1024;
    c.transport.output_bytes = 131072;
    ifn_http_server *server = NULL;
    if (!fail) {
        c.max_top_k = UINT32_MAX;
        assert(ifn_http_create(&c, &server) == IFN_SERVING_INVALID && !server);
        c.max_top_k = 7;
        c.request_defaults.top_k = 8;
        assert(ifn_http_create(&c, &server) == IFN_SERVING_INVALID && !server);
        c.max_top_k = 0;
        c.request_defaults.top_k = 0;
        char long_label[81];
        memset(long_label, 'x', 80);
        long_label[80] = 0;
        const char *invalid[] = {"", "bad\nlabel", "bad\"label", long_label};
        const char **fields[] = {&c.request_namespace, &c.build_id, &c.model_id};
        for (size_t field = 0; field < 3; field++) {
            for (size_t i = 0; i < sizeof invalid / sizeof *invalid; i++) {
                *fields[field] = invalid[i];
                assert(ifn_http_create(&c, &server) == IFN_SERVING_INVALID && !server);
            }
            *fields[field] = NULL;
        }
    }
    size_t descriptors = ifn_http_test_descriptors();
    ifn_serving_status status = ifn_http_create(&c, &server);
    if (status == IFN_SERVING_OK)
        assert(ifn_http_destroy(&server) == IFN_SERVING_OK);
    else
        assert(server == NULL);
    assert(ifn_http_test_descriptors() == descriptors);
    size_t calls = t.allocations;
    ifn_serving_test_end(&t);
    return calls;
}

int main(void) {
    size_t allocations = ifn_http_test_oom(0);
    assert(allocations > 4 && allocations < 1000);
    for (size_t i = 1; i <= allocations; i++)
        ifn_http_test_oom(i);
    printf(
        "HTTP/Keel startup OOM: %zu allocation boundaries, no owned memory or descriptor leaks\n",
        allocations);
    return 0;
}
