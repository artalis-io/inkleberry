/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_INKLING_IO_H
#define IFN_INFER_INKLING_IO_H
#include "infer_handles.h"
#include "ifn_chat.h"
#include "ifn_engine.h"

#define IFN_INFER_MAX_INPUT (32u * 1024u * 1024u)

/* Borrowed only for input preparation, under the session gate. */
typedef struct {
    ifn_tokenizer *tokenizer;
    uint64_t features;
    uint32_t vocabulary, batch_profile;
    bool graphs, batch_mtp;
    ifn_status (*attach)(ifn_infer_request *, const ifn_infer_input_v1 *,
                         const ifn_infer_request_config_v1 *);
} ifn_infer_inkling_policy;

typedef struct {
    ifn_infer_request base;
    ifn_decode_options decode;
    unsigned char scope[64];
    size_t scope_bytes;
} ifn_infer_inkling_request;

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
static inline ifn_infer_inkling_request *ifn_infer_inkling_input(ifn_infer_request *r) {
    return (ifn_infer_inkling_request *)r;
}
#endif

ifn_status ifn_infer_request_options(ifn_infer_request *, const ifn_infer_request_config_v1 *,
                                     ifn_chat_options *, const ifn_infer_inkling_policy *);
ifn_status ifn_inkling_prepare_input(ifn_infer_request *, const ifn_infer_input_v1 *,
                                     const ifn_infer_request_config_v1 *, ifn_infer_input_limits,
                                     const ifn_infer_inkling_policy *);
#endif
