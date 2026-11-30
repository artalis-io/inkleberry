/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_HTTP_H
#define IFN_HTTP_H
#include <serving/ifn_serving.h>
#include <serving/ifn_transport.h>
#include <serving/ifn_tools.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ifn_http_server ifn_http_server;

typedef struct {
    size_t struct_size;
    ifn_serving_config serving;
    ifn_transport_config transport;
    const ifn_transport_api_v1 *network;
    const char *model_alias;                      /* copied, bounded ASCII alias */
    ifn_infer_request_config_v1 request_defaults; /* extension spans outlive server */
    size_t answer_bytes; /* bounded escaped collected content + reasoning */
    uint64_t deadline_ns, stall_ns, shutdown_ns;
    /* Caller-owned worker: signal work, never run provider methods on the loop. */
    void (*dispatch)(void *);
    void *worker_context;
    /* Optional credential policy writes a verified principal (1..64 bytes).
     * No credentials configured means one anonymous loopback principal. */
    int (*authorize)(void *, ifn_infer_bytes, char *, size_t, size_t *);
    void *authorization_context;
    void (*listening)(void *, uint16_t); /* context = worker_context */
    /* Optional nonblocking loop observer, same context; never reenter the server. */
    void (*pulse)(void *, int ready);
    const ifn_tool_api *tools; /* optional model adapter, borrowed until destroy */
    ifn_tool_codec tools_codec;

} ifn_http_config;

ifn_serving_status ifn_http_create(const ifn_http_config *, ifn_http_server **);
ifn_serving *ifn_http_core(ifn_http_server *); /* worker bind/bootstrap accessor */
uint16_t ifn_http_port(const ifn_http_server *);
ifn_serving_status ifn_http_run(ifn_http_server *);
void ifn_http_stop(ifn_http_server *); /* thread-safe request; not a signal-handler API */
/* Requires joined/unbound worker; BUSY retains all storage on incomplete cleanup. */
ifn_serving_status ifn_http_destroy(ifn_http_server **);
#ifdef __cplusplus
}
#endif
#endif
