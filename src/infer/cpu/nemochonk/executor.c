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

static ifn_status ifn_nano_begin(ifn_infer_request *request) {
    ifn_nano_session_owner *owner = (ifn_nano_session_owner *)request->session;

    if (owner->lane)
        return IFN_OK;
    return ifn_nano_lane_create(ifn_nano_admitted(owner->session.base.model),
                                &owner->session.base.allocator, &owner->lane);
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
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!model)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_infer_lock(&model->busy))
        return IFN_BUSY;
    const ifn_nano_checkpoint *checkpoint = ifn_nano_admitted(model);
    ifn_infer_session_config_v1 cfg = {0};
    cfg.context_tokens = checkpoint->config.context;
    cfg.max_owned_host_bytes = limit;
    ifn_infer_session *s = NULL;
    ifn_status status =
        ifn_infer_attach_session_locked(model, &cfg, sizeof(ifn_nano_session_owner), &s);
    if (!status) {
        ifn_nano_session *owner = (ifn_nano_session *)s;
        owner->step = ifn_nano_cpu_step;
        owner->cleanup = ifn_nano_session_release;
        owner->executor =
            (ifn_infer_executor){ifn_nano_begin, ifn_nano_generate, ifn_nano_reset, true};
        s->profile = "nano-cpu-ordered-v1";
        s->state = IFN_HANDLE_READY;
        *out = s;
    }
    ifn_infer_unlock(&model->busy);
    return status;
}
