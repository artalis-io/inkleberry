/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Public ABI double for packaged-process lifecycle tests. Never GPU evidence. */
#include "serving_provider.h"
static ifn_serving_test ifn_service_test;

static ifn_status ifn_service_defaults(uint32_t kind, void *record, ifn_infer_error_v1 *error) {
    (void)error;
    if (kind == IFN_DEFAULT_MODEL) {
        ifn_infer_model_config_v1 *c = record;
        IFN_INFER_INIT(*c);
    } else if (kind == IFN_DEFAULT_SESSION) {
        ifn_infer_session_config_v1 *c = record;
        IFN_INFER_INIT(*c);
    } else if (kind == IFN_DEFAULT_REQUEST) {
        ifn_infer_request_config_v1 *c = record;
        IFN_INFER_INIT(*c);
        c->max_output_tokens = 128;
        c->output_kind = IFN_OUTPUT_TEXT;
        c->max_event_bytes = 4096;
        c->output_flags = IFN_INFER_OUTPUT_REASONING;
        c->top_p = .95f;
    } else
        return IFN_INVALID_ARGUMENT;
    return IFN_OK;
}

static ifn_status ifn_service_model_create(const ifn_infer_model_config_v1 *c,
                                           ifn_infer_model **out, ifn_infer_error_v1 *error) {
    (void)c;
    (void)error;
    ifn_serving_test_init(&ifn_service_test);
    *out = &ifn_service_test.model;
    return IFN_OK;
}

static ifn_status ifn_service_load(ifn_infer_model *m, const ifn_infer_source_v1 *s,
                                   ifn_infer_error_v1 *e) {
    (void)m;
    (void)s;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_service_session_create(ifn_infer_model *m,
                                             const ifn_infer_session_config_v1 *c,
                                             ifn_infer_session **out, ifn_infer_error_v1 *e) {
    (void)m;
    (void)c;
    (void)e;
    *out = &ifn_service_test.session;
    return IFN_OK;
}

static ifn_status ifn_service_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_service_session_close(ifn_infer_session **s, ifn_infer_error_v1 *e) {
    (void)e;
    *s = NULL;
    return IFN_OK;
}

static ifn_status ifn_service_model_close(ifn_infer_model **m, ifn_infer_error_v1 *e) {
    (void)e;
    *m = NULL;
    assert(!ifn_service_test.server && !ifn_service_test.live && !ifn_service_test.owners);
    assert(atomic_load(&ifn_service_test.creates) == atomic_load(&ifn_service_test.closes));
    assert(!pthread_cond_destroy(&ifn_service_test.changed));
    assert(!pthread_mutex_destroy(&ifn_service_test.gate));
    return IFN_OK;
}

static ifn_status ifn_service_request_create(ifn_infer_session *session,
                                             const ifn_infer_input_v1 *input,
                                             const ifn_infer_request_config_v1 *config,
                                             ifn_infer_request **out, ifn_infer_error_v1 *error) {
    const ifn_infer_message_v1 *message = input->messages.data;
    ifn_service_test.run_fail = input->messages.count && message[0].content.bytes == 5 &&
                                        !memcmp(message[0].content.data, "fault", 5)
                                    ? IFN_GPU_ERROR
                                    : IFN_OK;
    return ifn_serving_test_create(session, input, config, out, error);
}

IFN_API ifn_status IFN_INFER_CALL ifn_infer_get_api(uint32_t major, uint32_t minor,
                                                    const void **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (major != 1 || minor > 1)
        return IFN_UNSUPPORTED;
    static ifn_infer_api_v1 api;
    api = ifn_serving_test_api;
    api.defaults = ifn_service_defaults;
    api.model_create = ifn_service_model_create;
    api.model_load = ifn_service_load;
    api.model_close = ifn_service_model_close;
    api.session_create = ifn_service_session_create;
    api.session_prepare = ifn_service_prepare;
    api.session_close = ifn_service_session_close;
    api.request_create = ifn_service_request_create;
    *out = &api;
    return IFN_OK;
}
