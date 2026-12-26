/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_HTTP_H
#define IFN_HTTP_H
#include <serving/ifn_serving.h>
#include <serving/ifn_transport.h>
#include <serving/ifn_tools.h>
#include <serving/ifn_tools_images.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ifn_http_server ifn_http_server;

/* Compatibility default for hosts predating the sampling ceiling field. */
#define IFN_HTTP_LEGACY_MAX_TOP_K 200058u

/* Payload-free records. No principal, request header/body, generated content,
 * tool arguments or provider diagnostic strings are exposed to this sink. */
enum { IFN_HTTP_ADMITTED, IFN_HTTP_REJECTED, IFN_HTTP_FINISHED };

enum {
    IFN_HTTP_ERROR_NONE,
    IFN_HTTP_ERROR_INVALID_REQUEST,
    IFN_HTTP_ERROR_UNAUTHORIZED,
    IFN_HTTP_ERROR_MEDIA_TYPE,
    IFN_HTTP_ERROR_ADMISSION,
    IFN_HTTP_ERROR_UNAVAILABLE,
    IFN_HTTP_ERROR_DEADLINE,
    IFN_HTTP_ERROR_TRANSPORT,
    IFN_HTTP_ERROR_INVALID_OUTPUT,
    IFN_HTTP_ERROR_INCOMPLETE_GENERATION,
    IFN_HTTP_ERROR_BACKEND,
    IFN_HTTP_ERROR_CONTEXT_LIMIT
};

enum {
    IFN_HTTP_PENDING,
    IFN_HTTP_COMPLETED,
    IFN_HTTP_REJECTION,
    IFN_HTTP_CANCELLED,
    IFN_HTTP_DEADLINE,
    IFN_HTTP_OUTPUT_LIMIT,
    IFN_HTTP_INCOMPLETE,
    IFN_HTTP_BACKEND_FAILURE,
    IFN_HTTP_DISCONNECTED,
    IFN_HTTP_FAILED,
    IFN_HTTP_SHUTDOWN
};

typedef struct {
    char request_id[80], build_id[65], model_id[65];
    uint32_t event, outcome, error_code, http_status, response_complete;
    uint32_t native_called, native_reason, native_status, close_status, native_finish;
    uint32_t cleanup_complete, usage_valid, first_output, first_response, elapsed_valid;
    uint64_t elapsed_ns, queue_ns, first_output_ns, first_response_ns, run_ns;
    uint64_t input_tokens, generated_tokens;
} ifn_http_observation;

const char *ifn_http_event_name(uint32_t);
const char *ifn_http_outcome_name(uint32_t);
const char *ifn_http_error_name(uint32_t);

typedef struct {
    size_t struct_size;
    ifn_serving_config serving;
    ifn_transport_config transport;
    const ifn_transport_api_v1 *network;
    const char *model_alias;                      /* copied, bounded ASCII alias */
    ifn_infer_request_config_v1 request_defaults; /* extension spans outlive server */
    size_t answer_bytes; /* bounded escaped collected content + reasoning */
    /* After ifn_http_stop, admitted requests keep running for shutdown_ns; what
     * remains is then cancelled and given at most min(shutdown_ns, 5 s) to
     * retire. A second stop, or a session that becomes unusable, cancels at
     * once. */
    uint64_t deadline_ns, stall_ns, shutdown_ns;
    /* Caller-owned worker: signal work, never run provider methods on the loop. */
    void (*dispatch)(void *);
    void *worker_context;
    /* Optional credential policy writes a verified principal (1..64 bytes).
     * No credentials configured means one anonymous loopback principal.
     * prefix_cache requires this policy and nonempty verified credentials;
     * principals define trust domains, not arbitrary client-supplied cache keys. */
    int (*authorize)(void *, ifn_infer_bytes, char *, size_t, size_t *);
    void *authorization_context;
    void (*listening)(void *, uint16_t); /* context = worker_context */
    /* Optional nonblocking loop observer, same context; never reenter the server.
     * live is nonzero while the server is ready or still finishing admitted
     * requests after a stop; zero once it cancels or the session is unusable. */
    void (*pulse)(void *, int live);
    const ifn_tool_api *tools; /* optional model adapter, borrowed until destroy */
    ifn_tool_codec tools_codec;
    /* Copied, bounded safe ASCII. Namespace <=32 bytes; caller supplies a unique
     * process/replica namespace for globally unique IDs. Default is server-local.
     * Build/model IDs <=64 bytes are operator identity labels, not attestations. */
    const char *request_namespace, *build_id, *model_id;
    /* Optional loop-only sink: copy the borrowed record, return promptly without
     * reentry. Zero accepts; nonzero drops and increments a bounded-cardinality
     * metric. Sink failure must not alter request admission/execution. */
    int (*observe)(void *, const ifn_http_observation *);
    void *observation_context;
    /* Optional loop-only CPU count, separate mutable scratch from the worker.
     * Receives the same validated/owned input as generation. No GPU/admission.
     * Count the full prompt; never truncate to the configured context capacity. */
    ifn_status (*count_tokens)(void *, const ifn_infer_input_v1 *,
                               const ifn_infer_request_config_v1 *, uint64_t *);
    void *tokenizer_context;
    ifn_tool_codec count_codec;       /* separate loop-owned tool-encoding scratch */
    const ifn_tool_image_api *images; /* optional; NULL tools uses base for images only, otherwise
                                         base must equal tools */
    uint64_t image_tokens;            /* 1..5184 cells when enabled; packaged default 512 */
    uint64_t context_tokens;          /* actual prepared worker capacity, not model marketing */
    /* Messages sampling ceiling supplied by the model adapter. Zero and
     * the previous record extent preserve the original 200058 limit. */
    uint32_t max_top_k;
} ifn_http_config;

ifn_serving_status ifn_http_create(const ifn_http_config *, ifn_http_server **);
ifn_serving *ifn_http_core(ifn_http_server *); /* worker bind/bootstrap accessor */
uint16_t ifn_http_port(const ifn_http_server *);
ifn_serving_status ifn_http_run(ifn_http_server *);
/* Thread-safe request; not a signal-handler API. The first closes admission
 * and lets admitted requests finish; a second cancels them. */
void ifn_http_stop(ifn_http_server *);
/* After ifn_http_run: nonzero if it stopped because the session became unusable. */
int ifn_http_unusable(const ifn_http_server *);
/* Requires joined/unbound worker; BUSY retains all storage on incomplete cleanup. */
ifn_serving_status ifn_http_destroy(ifn_http_server **);
#ifdef __cplusplus
}
#endif
#endif
