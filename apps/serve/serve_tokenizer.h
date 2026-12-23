/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SERVE_TOKENIZER_H
#define IFN_SERVE_TOKENIZER_H
#include "serve_options.h"
#include <serving/ifn_http.h>

/* One owner per host. Callbacks and extension payloads borrow context through
 * worker join and HTTP destruction. Loop and worker codecs never share scratch.
 * Provider generation owns ordinary output streaming and stop decisions. */
typedef struct {
    void *context;
    void (*close)(void *);
    ifn_status (*count)(void *, const ifn_infer_input_v1 *, const ifn_infer_request_config_v1 *,
                        uint64_t *);
    ifn_tool_codec loop, worker;
    const ifn_tool_api *tools;
    const ifn_tool_image_api *images;
    ifn_infer_array request_extensions;
} ifn_serve_io;

typedef struct ifn_serve_adapter {
    const char *format_id;
    uint32_t max_top_k;
    /* On failure the output is empty. No GPU work or provider calls. */
    ifn_status (*open)(const ifn_serve_options *, const char *tokenizer_sha256, ifn_serve_io *);
} ifn_serve_adapter;

extern const ifn_serve_adapter ifn_serve_inkling;
#endif
