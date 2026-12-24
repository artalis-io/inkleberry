/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * CPU-only public provider fixture; native weights are mocked, never loaded. */
#ifndef IFN_TEST_FORMAL_INFER_FIXTURE_H
#define IFN_TEST_FORMAL_INFER_FIXTURE_H
#include "infer_mini.h"
#include "platform.h"
#include <assert.h>
#include <stdio.h>
static const ifn_infer_api_v1 *ifn_handle_api;

static inline void ifn_handle_init(void) {
    const void *api = NULL;
    assert(!ifn_infer_get_api(1, 1, &api));
    ifn_handle_api = api;
}

static inline ifn_infer_model *ifn_handle_model(void) {
    ifn_infer_model_config_v1 c;
    IFN_INFER_INIT(c);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_MODEL, &c, NULL));
    ifn_infer_model *m = NULL;
    assert(!ifn_handle_api->model_create(&c, &m, NULL));
    assert(!ifn_gpu_weights_create(&ifn_infer_mini_owner(m)->weights_config, &m->allocator,
                                   &ifn_infer_mini_owner(m)->weights));
    m->state = IFN_HANDLE_READY;
    return m;
}

static inline ifn_status ifn_handle_session_status(ifn_infer_model *m, ifn_infer_session **out) {
    ifn_infer_session_config_v1 c;
    IFN_INFER_INIT(c);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_SESSION, &c, NULL));
    return ifn_handle_api->session_create(m, &c, out, NULL);
}

static inline ifn_infer_session *ifn_handle_session(ifn_infer_model *m, bool prepared) {
    ifn_infer_session *s = NULL;
    assert(!ifn_handle_session_status(m, &s));
    if (prepared)
        assert(!ifn_handle_api->session_prepare(s, NULL));
    return s;
}

static inline ifn_status ifn_handle_request_status(ifn_infer_session *s, ifn_infer_request **out) {
    ifn_infer_request_config_v1 c;
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(c);
    IFN_INFER_INIT(input);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    c.output_kind = IFN_OUTPUT_DISCARD;
    c.max_output_tokens = 4;
    int32_t tokens[] = {65, 66};
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = tokens;
    input.token_count = 2;
    return ifn_handle_api->request_create(s, &input, &c, out, NULL);
}

static inline ifn_infer_request *ifn_handle_request(ifn_infer_session *s) {
    ifn_infer_request *r = NULL;
    assert(!ifn_handle_request_status(s, &r));
    return r;
}
#endif
