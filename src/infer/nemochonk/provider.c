/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "provider.h"
#include "chat_request.h"

static ifn_status ifn_nano_reply_status(ifn_infer_error_v1 *err, ifn_status rc) {
    return ifn_infer_error(err, rc, IFN_STAGE_VALIDATE, rc ? ifn_status_string(rc) : NULL);
}

static ifn_status IFN_INFER_CALL ifn_nano_backend(ifn_infer_backend_info_v1 *out,
                                                  ifn_infer_error_v1 *err) {
    ifn_infer_backend_info_v1 info = {
        .backend_id = ifn_infer_text("artalis.inkleberry.nano.qualification"),
        .engine_revision = ifn_infer_text(ifn_nano_provider_profile()),
        .compiled_features = IFN_NANO_MODEL_FEATURES,
        .pointer_bits = 64,
        .limit_scope = IFN_LIMIT_PROVIDER_PROCESS,
        .max_prepared_sessions = 1,
        .max_active_runs = 1};
    return ifn_nano_reply_status(err, ifn_infer_output(out, &info, sizeof info));
}

static ifn_status IFN_INFER_CALL ifn_nano_defaults(uint32_t kind, void *out,
                                                   ifn_infer_error_v1 *err) {
    ifn_status rc = ifn_infer_defaults(kind, out, err);
    if (rc)
        return rc;
    if (kind == IFN_DEFAULT_MODEL) {
        ifn_infer_model_config_v1 *cfg = out;
        cfg->weight_profile = ifn_infer_text(IFN_NANO_WEIGHT_PROFILE);
    } else if (kind == IFN_DEFAULT_SESSION) {
        ifn_infer_session_config_v1 *cfg = out;
        cfg->context_tokens = 8192;
        cfg->execution_profile = ifn_infer_text(ifn_nano_provider_profile());
    }
    return IFN_OK;
}

static ifn_status IFN_INFER_CALL ifn_nano_attach(ifn_infer_model *model,
                                                 const ifn_infer_session_config_v1 *cfg,
                                                 ifn_infer_session **out, ifn_infer_error_v1 *err) {
    if (out)
        *out = NULL;
    if (!out || !model || !((const ifn_nano_model_owner *)model)->provider_model)
        return ifn_infer_error(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid model or output");
    return ifn_nano_reply_status(err, ifn_nano_bind_session(model, cfg, out));
}

static ifn_status IFN_INFER_CALL ifn_nano_clear(ifn_infer_session *s, ifn_infer_error_v1 *err) {
    return ifn_nano_reply_status(err, s ? IFN_UNSUPPORTED : IFN_INVALID_ARGUMENT);
}

static ifn_status IFN_INFER_CALL ifn_nano_query(uint64_t id, uint32_t version, const void **out,
                                                ifn_infer_error_v1 *err) {
    (void)id;
    (void)version;
    if (out)
        *out = NULL;
    return ifn_nano_reply_status(err, out ? IFN_UNSUPPORTED : IFN_INVALID_ARGUMENT);
}

static const ifn_infer_api_v1 ifn_nano_api = {.struct_size = sizeof(ifn_infer_api_v1),
                                              .abi_major = IFN_INFER_ABI_MAJOR,
                                              .abi_minor = IFN_INFER_ABI_MINOR,
                                              .backend_info = ifn_nano_backend,
                                              .defaults = ifn_nano_defaults,
                                              .model_create = ifn_nano_model_create,
                                              .model_plan = ifn_nano_model_plan,
                                              .model_load = ifn_nano_model_load,
                                              .model_info = ifn_nano_model_info,
                                              .model_close = ifn_nano_model_close_v1,
                                              .session_create = ifn_nano_attach,
                                              .session_plan = ifn_nano_session_plan,
                                              .session_prepare = ifn_nano_session_prepare,
                                              .session_info = ifn_nano_session_info,
                                              .session_clear_cache = ifn_nano_clear,
                                              .session_close = ifn_nano_session_close_v1,
                                              .request_create = ifn_nano_provider_request,
                                              .request_run = ifn_nano_request_run,
                                              .request_cancel = ifn_infer_request_cancel,
                                              .request_progress = ifn_infer_request_progress,
                                              .request_result = ifn_infer_request_result,
                                              .request_close = ifn_infer_request_close,
                                              .query_extension = ifn_nano_query};

ifn_status IFN_INFER_CALL ifn_nano_get_api(uint32_t major, uint32_t minor, const void **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (major != IFN_INFER_ABI_MAJOR || minor > IFN_INFER_ABI_MINOR || sizeof(void *) != 8)
        return IFN_INFER_ABI_MISMATCH;
    *out = &ifn_nano_api;
    return IFN_OK;
}
