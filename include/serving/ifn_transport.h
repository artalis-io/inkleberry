/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TRANSPORT_H
#define IFN_TRANSPORT_H
#include <ifn_infer.h>
#ifdef __cplusplus
extern "C" {
#endif
/* HTTP transport boundary. No network-library, socket, loop or thread types.
 * Loop-thread calls except wake(). Request IDs are scoped to this instance.
 * Callback spans are borrowed only for that callback. Callbacks may call methods;
 * closed may reenter from abort. Never destroy from inside a callback. */
typedef struct ifn_transport ifn_transport;

typedef struct {
    uint32_t slot;
    uint64_t generation;
} ifn_transport_id;

typedef uint32_t ifn_transport_status;

enum {
    IFN_TRANSPORT_OK,
    IFN_TRANSPORT_BLOCKED,
    IFN_TRANSPORT_LIMIT,
    IFN_TRANSPORT_CLOSED,
    IFN_TRANSPORT_ERROR,
    IFN_TRANSPORT_INVALID
};

typedef struct {
    const char *name, *value;
} ifn_transport_header;

typedef struct {
    const char *method, *path;
} ifn_transport_route;

typedef struct {
    ifn_infer_bytes method, path, content_type, authorization, body;
    uint64_t started_ns; /* server clock at request head, before body reading */
    /* Present for transports advertising minor >= 1. Borrowed through request(). */
    ifn_infer_bytes api_key, api_version;
} ifn_transport_request;

typedef struct {
    void (*request)(void *, ifn_transport_id, const ifn_transport_request *);
    void (*writable)(void *, ifn_transport_id);
    void (*closed)(void *, ifn_transport_id, int completed);
    void (*listening)(void *, uint16_t); /* once, after binding */
    void (*tick)(void *);                /* also after wake; serialized on loop */
    void *context;
} ifn_transport_callbacks;

typedef struct {
    size_t struct_size;
    const char *bind_address; /* initial adapters enforce loopback only */
    uint16_t port;            /* 0 requests an ephemeral port */
    uint32_t connections, read_timeout_ms, request_timeout_ms, tick_ms;
    size_t body_bytes, output_bytes;
    uint64_t (*now_ns)(void *);
    void *clock_context;
    const ifn_transport_route *routes;
    size_t route_count;
    ifn_infer_allocator allocator;
    ifn_transport_callbacks callbacks;
} ifn_transport_config;

/* create copies configuration and retains callback/allocator contexts through
 * destroy. The caller keeps route strings valid until destroy. run blocks until
 * stop, which is loop-only. wake is bounded/thread-safe and never calls tick
 * synchronously. Destroy only after run returns and all producers are joined.
 * begin borrows type/header strings only for the call and commits/copies them;
 * validate application input before calling it. A begin
 * failure can have committed a prefix: abort rather than starting a second head.
 * write OK copies the WHOLE buffer; BLOCKED copies ZERO bytes and arranges a
 * writable callback. LIMIT can never fit. ERROR may have made wire progress:
 * abort; NEVER replay. pending counts accepted bytes not handed to the kernel,
 * not peer receipts. finish waits for pending output to drain before closed(1).
 * closed(0) invalidates the ID before callback; no subsequent writes are valid.
 * Unknown/stale IDs must not affect a recycled connection. */
typedef struct {
    size_t struct_size;
    uint32_t major, minor;
    const char *backend, *version;
    ifn_transport_status (*create)(const ifn_transport_config *, ifn_transport **);
    ifn_transport_status (*run)(ifn_transport *);
    uint16_t (*port)(const ifn_transport *);
    int (*wake)(ifn_transport *);
    ifn_transport_status (*begin)(ifn_transport *, ifn_transport_id, unsigned, const char *,
                                  const ifn_transport_header *, size_t);
    ifn_transport_status (*write)(ifn_transport *, ifn_transport_id, const void *, size_t);
    ifn_transport_status (*finish)(ifn_transport *, ifn_transport_id);
    uint64_t (*progress)(ifn_transport *, ifn_transport_id); /* monotonic bytes handed to OS */
    size_t (*pending)(ifn_transport *, ifn_transport_id);
    ifn_transport_status (*abort_response)(ifn_transport *, ifn_transport_id);
    void (*stop)(ifn_transport *);
    void (*destroy)(ifn_transport **);
} ifn_transport_api_v1;
#ifdef __cplusplus
}
#endif
#endif
