/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_lifecycle.h"
#include "infer_mini.h"

static ifn_status ifn_infer_session_local_plan_locked(ifn_infer_session *s,
                                                      ifn_infer_memory_plan_v1 *v) {
    uint64_t bytes = 0;
    ifn_status rc = ifn_session_owned_plan(ifn_infer_mini_owner(s->model)->weights,
                                           &ifn_infer_mini_lane(s)->config, &s->allocator, &bytes);
    if (rc)
        return rc;
    memset(v, 0, sizeof *v);
    v->owned_host_bytes = sizeof(ifn_infer_mini_session) + atomic_load(&s->budget.live);
    v->owned_device_bytes = v->peak_owned_device_bytes = bytes;
    v->unknown_fields = UINT64_C(1) | IFN_INFER_UNKNOWN_VENDOR;
    return IFN_OK;
}

ifn_status ifn_infer_session_create(ifn_infer_model *m, const ifn_infer_session_config_v1 *c,
                                    ifn_infer_session **out, ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (rc || !out || !m)
        return ifn_infer_error(e, rc ? rc : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid session arguments");
    rc = ifn_infer_no_extensions(c->extensions);
    if (rc)
        return ifn_infer_native_error(e, rc, IFN_STAGE_VALIDATE);
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    if (c->context_tokens < 64 || c->context_tokens > 1048576 ||
        c->max_owned_host_bytes < sizeof(ifn_infer_mini_session))
        return ifn_infer_error(e, IFN_LIMIT, IFN_STAGE_VALIDATE,
                               "session context or host budget invalid");
    sc.context_tokens = (uint32_t)c->context_tokens;

    const struct {
        const char *name;
        uint32_t kv_format, use_graphs;
    } profiles[] = {{"bf16-eager", 0, 0},
                    {"fp8-eager", 1, 0},
                    {"q4-eager", 2, 0},
                    {"bf16-graph", 0, 1},
                    {"fp8-graph", 1, 1},
                    {"q4-graph", 2, 1},
                    {IFN_INFER_BATCH_PROFILE_MMA_V1, 1, 0},
                    {IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1, 1, 0}};

    const char *profile = NULL;
    for (size_t i = 0; i < sizeof profiles / sizeof profiles[0]; i++)
        if (ifn_infer_equal(c->execution_profile, profiles[i].name)) {
            sc.kv_format = profiles[i].kv_format;
            sc.use_graphs = profiles[i].use_graphs;
            profile = profiles[i].name;
        }
    if (profile && !strcmp(profile, IFN_INFER_BATCH_PROFILE_MMA_V1) &&
        (ifn_infer_mini_owner(m)->weights_config.mode != 2 ||
         ifn_infer_mini_owner(m)->weights_config.with_mtp))
        return ifn_infer_error(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE,
                               "MMA requires NVFP4 AR weights");
    if (profile && !strcmp(profile, IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1) &&
        (ifn_infer_mini_owner(m)->weights_config.mode != 2 ||
         !ifn_infer_mini_owner(m)->weights_config.with_mtp))
        return ifn_infer_error(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE,
                               "MTP1 cohort requires NVFP4 MTP weights");
    if (!profile)
        return ifn_infer_error(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE, "unknown execution profile");
    if (!ifn_infer_lock(&m->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "model busy");
    ifn_infer_session *s;
    rc = ifn_infer_attach_session_locked(m, c, sizeof(ifn_infer_mini_session), &s);
    if (!rc) {
        ifn_infer_mini_session *lane = ifn_infer_mini_lane(s);
        lane->config = sc;
        s->profile = profile;
    }
    ifn_infer_unlock(&m->busy);
    if (rc)
        return ifn_infer_error(e, rc, IFN_STAGE_VALIDATE,
                               rc == IFN_INFER_NOT_READY ? "model not ready" : "allocate session");
    *out = s;
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}

ifn_status ifn_infer_session_plan(ifn_infer_session *s, ifn_infer_memory_plan_v1 *out,
                                  ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_infer_memory_plan_v1 v = {0};
    ifn_status rc = ifn_infer_session_local_plan_locked(s, &v);
    if (!rc)
        rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&s->busy);
    return ifn_infer_model_native_error(s->model, e, rc, IFN_STAGE_VALIDATE);
}

ifn_status ifn_infer_session_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_PREPARE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_PREPARE, "session busy");
    ifn_infer_mini_session *lane = ifn_infer_mini_lane(s);
    ifn_infer_mini_model *owner = ifn_infer_mini_owner(s->model);
    ifn_status rc = s->state == IFN_HANDLE_CREATED ? IFN_OK : IFN_INFER_INVALID_STATE;
    ifn_infer_memory_plan_v1 v = {0};
    if (!rc)
        rc = ifn_infer_session_local_plan_locked(s, &v);
    if (!rc && v.peak_owned_device_bytes > s->device_budget)
        rc = IFN_LIMIT;
    if (!rc) {
        s->state = IFN_HANDLE_PREPARING;
        rc = ifn_session_create(owner->weights, &lane->config, &s->allocator, &lane->native);
        s->state = rc ? ((rc == IFN_BUSY && !lane->native) ? IFN_HANDLE_CREATED : IFN_HANDLE_FAILED)
                      : IFN_HANDLE_READY;
    }
    ifn_infer_unlock(&s->busy);
    return ifn_infer_model_native_error(s->model, e, rc, IFN_STAGE_PREPARE);
}

ifn_status ifn_infer_session_info(ifn_infer_session *s, ifn_infer_session_info_v1 *out,
                                  ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_infer_mini_session *lane = ifn_infer_mini_lane(s);
    ifn_infer_mini_model *owner = ifn_infer_mini_owner(s->model);
    ifn_infer_session_info_v1 v = {0};
    v.state = s->state;
    v.max_active_runs = 1;
    v.context_tokens = lane->config.context_tokens;
    v.enabled_features =
        s->state == IFN_HANDLE_READY ? IFN_INFER_FEATURES & ~IFN_INFER_CAP_PREFIX_CACHE : 0;
    if (!owner->vision || lane->config.use_graphs || ifn_infer_batch_profile_kind(s))
        v.enabled_features &= ~IFN_INFER_CAP_IMAGE_INPUT;
    if (!owner->weights_config.with_mtp)
        v.enabled_features &= ~IFN_INFER_CAP_SPECULATION;
    if (lane->cache_scope_bytes)
        v.enabled_features |= IFN_INFER_CAP_PREFIX_CACHE;
    if (!owner->verify_artifacts)
        v.enabled_features &= ~IFN_INFER_CAP_ARTIFACT_VERIFY;
    v.resolved_execution_profile = ifn_infer_text(s->profile);
    ifn_status rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&s->busy);
    return ifn_infer_model_native_error(s->model, e, rc, IFN_STAGE_VALIDATE);
}

ifn_status ifn_infer_session_clear(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_infer_mini_session *lane = ifn_infer_mini_lane(s);
    ifn_status rc = s->batch                       ? IFN_BUSY
                    : s->state == IFN_HANDLE_READY ? ifn_session_prefix_cache(lane->native, 0)
                                                   : IFN_INFER_NOT_READY;
    if (!rc)
        lane->cache_scope_bytes = 0;
    ifn_infer_unlock(&s->busy);
    return ifn_infer_model_native_error(s->model, e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_infer_session_local_cleanup(ifn_infer_session *s, uint32_t previous) {
    (void)previous;
    return ifn_session_destroy(&ifn_infer_mini_lane(s)->native);
}

ifn_status ifn_infer_session_close(ifn_infer_session **ptr, ifn_infer_error_v1 *e) {
    return ifn_infer_release_session(ptr, e, ifn_infer_session_local_cleanup);
}
