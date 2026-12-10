/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Public ABI double for packaged-process lifecycle tests. Never GPU evidence. */
#include "serving_provider.h"
#include <ifn_infer_vision.h>
static bool ifn_service_vision;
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
    (void)error;
    ifn_service_vision = (c->required_features & IFN_INFER_CAP_IMAGE_INPUT) != 0;
    if (ifn_service_vision) {
        assert(c->extensions.count == 2);
        const ifn_infer_extension_v1 *ext = c->extensions.data;
        assert(ext[1].id == IFN_INFER_EXT_VISION_MODEL);
        const ifn_infer_vision_model_v1 *v = ext[1].payload;
        assert(v->hdr.struct_size == sizeof *v && v->max_images == 1 && v->max_image_tokens == 512);
    }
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
    (void)e;
    if (ifn_service_vision)
        assert(c->execution_profile.bytes == 9 &&
               !memcmp(c->execution_profile.data, "fp8-eager", 9));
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
    ifn_status status = ifn_serving_test_create(session, input, config, out, error);
    if (!status && input->messages.count && message[0].content.bytes == 4 &&
        !memcmp(message[0].content.data, "slow", 4))
        (*out)->batch_events = 1;
    return status;
}

/* A paced test-only request makes disconnect/admission schedules observable.
 * It is not a model simulation and is never shipped as a native provider. */
static ifn_status ifn_service_request_run(ifn_infer_request *r, ifn_infer_emit_fn emit,
                                          void *context, ifn_infer_error_v1 *error) {
    if (!r->batch_events)
        return ifn_serving_test_run(r, emit, context, error);
    unsigned emitted = 0;
    while (emitted < 1000 && !atomic_load(&r->cancelled)) {
        ifn_infer_event_v1 event;
        IFN_INFER_INIT(event);
        event.kind = IFN_EVENT_CONTENT;
        event.sequence = emitted++;
        event.text = (ifn_infer_bytes){"x", 1};
        if (emit(context, &event) == IFN_CALLBACK_CANCEL)
            atomic_store(&r->cancelled, true);
        struct timespec delay = {0, 10000000};
        nanosleep(&delay, NULL);
    }
    IFN_INFER_INIT(r->result);
    r->result.status = atomic_load(&r->cancelled) ? IFN_CANCELLED : IFN_OK;
    r->result.finish_reason = r->result.status ? IFN_FINISH_CANCELLED_V1 : IFN_FINISH_EOS_V1;
    r->result.input_tokens = 12;
    r->result.generated_tokens = emitted;
    atomic_store(&r->sealed, true);
    return r->result.status;
}

static ifn_status ifn_service_vision_defaults(ifn_infer_vision_model_v1 *v, ifn_infer_error_v1 *e) {
    (void)e;
    if (!v || v->hdr.struct_size != sizeof *v || v->hdr.flags != 0)
        return IFN_INVALID_ARGUMENT;
    IFN_INFER_INIT(*v);
    v->max_images = 1;
    v->max_image_tokens = 512;
    return IFN_OK;
}

static ifn_status ifn_service_query(uint64_t id, uint32_t version, const void **out,
                                    ifn_infer_error_v1 *e) {
    (void)e;
    static const ifn_infer_vision_api_v1 v = {
        .struct_size = sizeof v, .version = 1, .defaults = ifn_service_vision_defaults};
    *out = NULL;
    if (id != IFN_INFER_EXT_VISION_API || version > 1)
        return IFN_UNSUPPORTED;
    *out = &v;
    return IFN_OK;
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
    api.query_extension = ifn_service_query;
    api.request_create = ifn_service_request_create;
    api.request_run = ifn_service_request_run;
    *out = &api;
    return IFN_OK;
}
