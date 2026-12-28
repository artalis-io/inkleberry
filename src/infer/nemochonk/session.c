/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "request.h"

ifn_status ifn_nano_session_options(const ifn_infer_model *model,
                                    const ifn_infer_session_config_v1 *cfg, const char *profile) {
    ifn_status rc = ifn_infer_input(cfg, sizeof *cfg);
    if (!rc)
        rc = ifn_infer_no_extensions(cfg->extensions);
    if (rc)
        return rc;
    if (model->state != IFN_HANDLE_READY)
        return IFN_INFER_NOT_READY;
    if (((const ifn_nano_model_owner *)model)->provider_model && model->children)
        return IFN_BUSY;
    if (!ifn_infer_equal(cfg->execution_profile, profile))
        return IFN_UNSUPPORTED;
    if (!cfg->context_tokens || cfg->context_tokens > ifn_nano_admitted(model)->config.context)
        return IFN_LIMIT;
    return IFN_OK;
}

static ifn_status ifn_nano_cleanup(ifn_infer_session *session, uint32_t previous) {
    return ((ifn_nano_session *)session)->cleanup(session, previous);
}

ifn_status ifn_nano_session_close(ifn_infer_session **session) {
    return ifn_nano_session_close_v1(session, NULL);
}

ifn_status IFN_INFER_CALL ifn_nano_session_close_v1(ifn_infer_session **session,
                                                    ifn_infer_error_v1 *err) {
    return ifn_infer_release_session(session, err, ifn_nano_cleanup);
}

/* Only explicitly staged owners implement the V1 preparation protocol.
 * The original qualification executors still acquire lazily on begin. */
static ifn_status ifn_nano_lock_session(ifn_infer_session *s) {
    if (!s || !((ifn_nano_session *)s)->prepare)
        return IFN_INVALID_ARGUMENT;
    return ifn_infer_lock(&s->busy) ? IFN_OK : IFN_BUSY;
}

ifn_status IFN_INFER_CALL ifn_nano_session_prepare(ifn_infer_session *s, ifn_infer_error_v1 *err) {
    ifn_status rc = ifn_nano_lock_session(s);
    if (!rc) {
        if (s->state != IFN_HANDLE_CREATED)
            rc = IFN_INFER_INVALID_STATE;
        else {
            s->state = IFN_HANDLE_PREPARING;
            rc = ((ifn_nano_session *)s)->prepare(s);
            s->state = rc == IFN_GPU_ERROR ? IFN_HANDLE_POISONED
                       : rc                ? IFN_HANDLE_FAILED
                                           : IFN_HANDLE_READY;
        }
        ifn_infer_unlock(&s->busy);
    }
    return ifn_infer_error(err, rc, IFN_STAGE_PREPARE, rc ? ifn_status_string(rc) : NULL);
}

ifn_status IFN_INFER_CALL ifn_nano_session_plan(ifn_infer_session *s, ifn_infer_memory_plan_v1 *out,
                                                ifn_infer_error_v1 *err) {
    ifn_status rc = ifn_nano_lock_session(s);
    if (!rc) {
        rc = ifn_infer_output(out, &((ifn_nano_session *)s)->plan, sizeof *out);
        ifn_infer_unlock(&s->busy);
    }
    return ifn_infer_error(err, rc, IFN_STAGE_VALIDATE, rc ? ifn_status_string(rc) : NULL);
}

ifn_status IFN_INFER_CALL ifn_nano_session_info(ifn_infer_session *s,
                                                ifn_infer_session_info_v1 *out,
                                                ifn_infer_error_v1 *err) {
    ifn_status rc = ifn_nano_lock_session(s);
    if (!rc) {
        ifn_infer_session_info_v1 info = {
            .state = s->state,
            .max_active_runs = 1,
            .context_tokens = s->context_tokens,
            .enabled_features = s->state == IFN_HANDLE_READY ? IFN_NANO_MODEL_FEATURES : 0,
            .resolved_execution_profile = ifn_infer_text(s->profile)};
        rc = ifn_infer_output(out, &info, sizeof info);
        ifn_infer_unlock(&s->busy);
    }
    return ifn_infer_error(err, rc, IFN_STAGE_VALIDATE, rc ? ifn_status_string(rc) : NULL);
}
