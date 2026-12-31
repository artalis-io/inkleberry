/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "device_session.h"
#include "engine/nemochonk/device_lane.h"

typedef struct {
    ifn_nano_session session;
    ifn_nano_text text;
    ifn_nano_device_lane lane;
    ifn_device_backend backend;
    void *stream;
    int32_t (*fill)(void *, int32_t, size_t, void *);
} ifn_nano_device_owner;

static ifn_status ifn_nano_device_release(ifn_infer_session *s, uint32_t previous) {
    (void)previous;
    return ifn_nano_device_close(&((ifn_nano_device_owner *)s)->lane);
}

static ifn_status ifn_nano_device_prepare_session(ifn_infer_session *session) {
    ifn_nano_device_owner *o = (ifn_nano_device_owner *)session;
    if (o->lane.text)
        return IFN_OK;
    ifn_status status = ifn_nano_bind_text(ifn_nano_admitted(session->model), &o->text);
    if (!status)
        status =
            ifn_nano_device_prepare_sized(&o->lane, &o->text, session->context_tokens, &o->backend,
                                          o->stream, (size_t)session->device_budget, o->fill);
    return status;
}

static ifn_status ifn_nano_device_begin(ifn_infer_request *r) {
    return ifn_nano_device_prepare_session(r->session);
}

static ifn_status ifn_nano_device_reset(ifn_infer_session *s) {
    ifn_nano_device_lane *lane = &((ifn_nano_device_owner *)s)->lane;
    if (!lane->text)
        return ifn_nano_device_close(lane);
#ifdef IFN_PARITY_CONTROL
    lane->decode = false;
#endif
    return ifn_nano_history_reset(&lane->history);
}

#ifdef IFN_DEVICE_GREEDY_CONTROL
static ifn_status ifn_nano_device_token(ifn_infer_request *r, uint32_t token, unsigned *winner) {
    ifn_nano_device_owner *o = (ifn_nano_device_owner *)r->session;
    ifn_status status =
        ifn_nano_device_greedy(&o->lane, token, winner, ifn_infer_request_cancelled, r);
#ifdef IFN_PARITY_CONTROL
    /* The final prompt token, including its first readout, stays eager. */
    if (!status && winner)
        o->lane.decode = true;
#endif
    return status;
}
#else
static ifn_status ifn_nano_device_token(ifn_infer_request *r, uint32_t token, float *logits) {
    ifn_nano_device_owner *o = (ifn_nano_device_owner *)r->session;
    return ifn_nano_device_step(&o->lane, token, logits, logits ? 262144u : 0,
                                ifn_infer_request_cancelled, r, NULL, NULL);
}
#endif

ifn_status ifn_nano_device_session_open(ifn_infer_model *model, uint64_t host_limit,
                                        size_t device_limit, const ifn_device_backend *backend,
                                        void *stream,
                                        int32_t (*fill)(void *, int32_t, size_t, void *),
                                        ifn_infer_session **out) {
    ifn_infer_session_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    cfg.context_tokens = model ? ifn_nano_admitted(model)->config.context : 0;
    cfg.max_owned_host_bytes = host_limit;
    cfg.max_owned_device_bytes = device_limit;
    cfg.execution_profile = ifn_infer_text(IFN_NANO_DEVICE_PROFILE);
    return ifn_nano_device_session_configure(model, &cfg, backend, stream, fill, out);
}

ifn_status ifn_nano_device_session_configure(ifn_infer_model *model,
                                             const ifn_infer_session_config_v1 *cfg,
                                             const ifn_device_backend *backend, void *stream,
                                             int32_t (*fill)(void *, int32_t, size_t, void *),
                                             ifn_infer_session **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!model || !backend || !backend->available || !backend->allocate || !backend->release ||
        !backend->sync || !backend->copy || !stream || !fill)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_infer_lock(&model->busy))
        return IFN_BUSY;
    const char *profile = IFN_NANO_DEVICE_PROFILE;
    ifn_status status = ifn_nano_session_options(model, cfg, profile);
    ifn_nano_history_plan plan;
    size_t work = ifn_nano_work_bytes();
    if (!status && model->children)
        status = IFN_BUSY;
    if (!status && (cfg->max_owned_device_bytes < work || cfg->max_owned_device_bytes > SIZE_MAX))
        status = IFN_LIMIT;
    if (!status)
        status = ifn_nano_plan_history((size_t)cfg->context_tokens,
                                       (size_t)cfg->max_owned_device_bytes - work, &plan);
    ifn_infer_session *s = NULL;
    if (!status)
        status = ifn_infer_attach_session_locked(model, cfg, sizeof(ifn_nano_device_owner), &s);
    if (!status) {
        ifn_nano_device_owner *o = (ifn_nano_device_owner *)s;
        o->backend = *backend;
        o->stream = stream;
        o->fill = fill;
        o->session.cleanup = ifn_nano_device_release;
        o->session.step = ifn_nano_device_token;
        o->session.executor = (ifn_infer_executor){ifn_nano_device_begin, ifn_nano_generate,
                                                   ifn_nano_device_reset, true};
        s->profile = profile;
        if (((const ifn_nano_model_owner *)model)->provider_model) {
            o->session.prepare = ifn_nano_device_prepare_session;
            o->session.executor.begin = NULL;
            o->session.plan =
                (ifn_infer_memory_plan_v1){.owned_host_bytes = sizeof *o,
                                           .owned_device_bytes = plan.bytes + work,
                                           .peak_owned_device_bytes = plan.bytes + work,
                                           .unknown_fields = IFN_INFER_MEMORY_UNKNOWN_VENDOR};
        } else
            s->state = IFN_HANDLE_READY;
        *out = s;
    }
    ifn_infer_unlock(&model->busy);
    return status;
}
