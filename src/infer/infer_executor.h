/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_EXECUTOR_H
#define IFN_INFER_EXECUTOR_H
#include "ifn_infer.h"
#include <stdbool.h>

/* Tokens are borrowed from the request until generate returns. Publish
 * progress through the request, stop when the token callback returns zero,
 * and set eos only when the provider reached its own end token. */
typedef struct {
    const int32_t *tokens;
    size_t token_count;
    size_t max_output_tokens;
    bool eos;
} ifn_infer_generation;

bool ifn_infer_request_cancelled(void *);
void ifn_infer_request_prefilled(void *, uint64_t);
int ifn_infer_request_token_event(void *, int32_t);
/* Single-request execution, borrowed for the synchronous call. The session
 * gate covers begin, generation, cleanup and terminal publication. Begin is
 * optional and recoverable. Generate owns prefill, decode and retirement.
 * A non-cancellation generation failure poisons the session. A NULL reset
 * requires the provider to retire or invalidate its sequence before return. */
typedef ifn_status (*ifn_infer_reset_fn)(ifn_infer_session *);

typedef struct {
    ifn_status (*begin)(ifn_infer_request *);
    ifn_status (*generate)(ifn_infer_request *, ifn_infer_generation *);
    ifn_infer_reset_fn reset;
    bool seal_poisoned;
} ifn_infer_executor;

ifn_status ifn_infer_request_execute(ifn_infer_request *, ifn_infer_emit_fn, void *,
                                     ifn_infer_error_v1 *, const ifn_infer_executor *);

/* Greedy token-only admission. The provider owns the vocabulary and EOS
 * policy. Input is copied. No text, image, batch or sampling extensions. */
ifn_status ifn_infer_request_create_tokens(ifn_infer_session *, const ifn_infer_input_v1 *,
                                           const ifn_infer_request_config_v1 *, uint32_t vocabulary,
                                           ifn_infer_request **, ifn_infer_error_v1 *);
#endif
