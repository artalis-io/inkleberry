/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_CHAT_REQUEST_H
#define IFN_NANO_CHAT_REQUEST_H
#include "request.h"
#include "model/nemochonk/tekken.h"

/* Private chat adapter. The execution owner keeps the immutable pinned
 * vocabulary alive through request close. Message spans and this record
 * need only survive creation. No model-specific public ABI extension. */
typedef struct {
    ifn_infer_input_v1 input;
    const ifn_nano_vocab *vocab;
    uint32_t effort;
} ifn_nano_chat_input;

ifn_status ifn_nano_chat_create(ifn_infer_session *, const ifn_nano_chat_input *,
                                const ifn_infer_request_config_v1 *, ifn_infer_request **,
                                ifn_infer_error_v1 *);
#endif
