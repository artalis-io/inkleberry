/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_CHAT_REQUEST_H
#define IFN_NANO_CHAT_REQUEST_H
#include "request.h"

/* Private provider-scoped extension. Chat requires one explicit v1 effort.
 * Input, messages and extension storage need only survive creation. */
#define IFN_NANO_EXT_CHAT UINT64_C(0x4e414e4f)

typedef struct {
    ifn_infer_in hdr;
    uint32_t effort, reserved;
} ifn_nano_chat_options_v1;

ifn_status IFN_INFER_CALL ifn_nano_chat_create(ifn_infer_session *, const ifn_infer_input_v1 *,
                                               const ifn_infer_request_config_v1 *,
                                               ifn_infer_request **, ifn_infer_error_v1 *);
/* Literal text encodes ordinary bytes without BOS, chat markers or effort.
 * Both text inputs use visible output. ID input retains the raw token contract. */
ifn_status IFN_INFER_CALL ifn_nano_provider_request(ifn_infer_session *, const ifn_infer_input_v1 *,
                                                    const ifn_infer_request_config_v1 *,
                                                    ifn_infer_request **, ifn_infer_error_v1 *);
#endif
