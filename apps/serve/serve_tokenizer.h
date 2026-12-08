/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SERVE_TOKENIZER_H
#define IFN_SERVE_TOKENIZER_H
#include <serving/ifn_tools.h>
typedef struct ifn_serve_tokenizer ifn_serve_tokenizer;
/* Verified immutable tables; distinct loop and worker scratch. No GPU methods. */
ifn_status ifn_serve_tokenizer_open(const char *, const char *, ifn_serve_tokenizer **);
void ifn_serve_tokenizer_close(ifn_serve_tokenizer *);
ifn_tool_codec ifn_serve_tokenizer_codec(ifn_serve_tokenizer *, int worker);
ifn_status ifn_serve_tokenizer_count(void *, const ifn_infer_input_v1 *,
                                     const ifn_infer_request_config_v1 *, uint64_t *);
#endif
