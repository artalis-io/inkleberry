/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "executor.h"
#include "cpu/nemochonk/lane.h"

typedef struct {
    ifn_nano_session session;
    ifn_nano_lane *lane;
} ifn_nano_session_owner;

static ifn_status ifn_nano_session_release(ifn_infer_session *session, uint32_t previous) {
    (void)previous;
    ifn_nano_lane_destroy(((ifn_nano_session_owner *)session)->lane);
    return IFN_OK;
}

static ifn_status ifn_nano_cpu_prepare(ifn_infer_session *session) {
    ifn_nano_session_owner *owner = (ifn_nano_session_owner *)session;

    if (owner->lane)
        return IFN_OK;
    return ifn_nano_lane_create_sized(ifn_nano_admitted(owner->session.base.model),
                                      session->context_tokens, &owner->session.base.allocator,
                                      &owner->lane);
}

static ifn_status ifn_nano_begin(ifn_infer_request *request) {
    return ifn_nano_cpu_prepare(request->session);
}

static ifn_status ifn_nano_reset(ifn_infer_session *session) {
    ifn_nano_lane_reset(((ifn_nano_session_owner *)session)->lane);
    return IFN_OK;
}

static ifn_status ifn_nano_cpu_step(ifn_infer_request *request, uint32_t token, float *logits) {
    ifn_nano_session_owner *owner = (ifn_nano_session_owner *)request->session;
    return ifn_nano_step(owner->lane, token, logits, logits ? 262144u : 0,
                         ifn_infer_request_cancelled, request, NULL, NULL);
}

ifn_status ifn_nano_session_open(ifn_infer_model *model, uint64_t limit, ifn_infer_session **out) {
    ifn_infer_session_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    cfg.context_tokens = model ? ifn_nano_admitted(model)->config.context : 0;
    cfg.max_owned_host_bytes = limit;
    cfg.execution_profile = ifn_infer_text("nano-cpu-ordered-v1");
    return ifn_nano_session_configure(model, &cfg, out);
}

ifn_status ifn_nano_session_configure(ifn_infer_model *model,
                                      const ifn_infer_session_config_v1 *cfg,
                                      ifn_infer_session **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!model)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_infer_lock(&model->busy))
        return IFN_BUSY;
    const char *profile = "nano-cpu-ordered-v1";
    ifn_infer_session *s = NULL;
    ifn_status status = ifn_nano_session_options(model, cfg, profile);
    if (!status)
        status = ifn_infer_attach_session_locked(model, cfg, sizeof(ifn_nano_session_owner), &s);
    if (!status) {
        ifn_nano_session *owner = (ifn_nano_session *)s;
        owner->step = ifn_nano_cpu_step;
        owner->cleanup = ifn_nano_session_release;
        owner->executor =
            (ifn_infer_executor){ifn_nano_begin, ifn_nano_generate, ifn_nano_reset, true};
        s->profile = profile;
        if (((const ifn_nano_model_owner *)model)->provider_model) {
            owner->prepare = ifn_nano_cpu_prepare;
            owner->plan.unknown_fields = IFN_INFER_MEMORY_UNKNOWN_HOST;
            owner->executor.begin = NULL;
        } else
            s->state = IFN_HANDLE_READY;
        *out = s;
    }
    ifn_infer_unlock(&model->busy);
    return status;
}
