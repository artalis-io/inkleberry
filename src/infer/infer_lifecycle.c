/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_lifecycle.h"
#include "internal.h"

ifn_status ifn_infer_resolve_allocator(ifn_infer_allocator allocator, ifn_options *out) {
    ifn_options options = IFN_OPTIONS_INIT;
    options.context = allocator.context;
    options.allocate = allocator.allocate;
    options.release = allocator.release;
    return ifn_options_resolve(&options, out);
}

ifn_status ifn_infer_allocate_model(const ifn_infer_model_config_v1 *c, const ifn_options *a,
                                    size_t bytes, ifn_infer_model **out) {
    *out = NULL;
    if (bytes < sizeof(ifn_infer_model) || bytes > c->max_owned_host_bytes)
        return IFN_LIMIT;
    ifn_infer_model *m = ifn_infer_alloc(a, bytes);
    if (!m)
        return IFN_OUT_OF_MEMORY;
    memset(m, 0, bytes);
    ifn_infer_budget_init(&m->budget, a, c->max_owned_host_bytes - bytes, &m->allocator);
    atomic_flag_clear(&m->busy);
    m->device_budget = c->max_owned_device_bytes;
    *out = m;
    return IFN_OK;
}

ifn_status ifn_infer_attach_session_locked(ifn_infer_model *m, const ifn_infer_session_config_v1 *c,
                                           size_t bytes, ifn_infer_session **out) {
    *out = NULL;
    if (m->state != IFN_HANDLE_READY || m->children == UINT32_MAX)
        return IFN_INFER_NOT_READY;
    if (c->context_tokens > UINT32_MAX || bytes < sizeof(ifn_infer_session) ||
        bytes > c->max_owned_host_bytes)
        return IFN_LIMIT;
    ifn_infer_session *s = ifn_infer_alloc(&m->allocator, bytes);
    if (!s)
        return IFN_OUT_OF_MEMORY;
    memset(s, 0, bytes);
    s->model = m;
    s->context_tokens = (uint32_t)c->context_tokens;
    s->device_budget = c->max_owned_device_bytes;
    ifn_infer_budget_init(&s->budget, &m->allocator, c->max_owned_host_bytes - bytes,
                          &s->allocator);
    atomic_flag_clear(&s->busy);
    m->children++;
    *out = s;
    return IFN_OK;
}

ifn_status ifn_infer_release_model(ifn_infer_model **ptr, ifn_infer_error_v1 *e,
                                   ifn_infer_model_cleanup cleanup) {
    if (!ptr)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE, "missing handle pointer");
    ifn_infer_model *m = *ptr;
    if (!m)
        return ifn_infer_error(e, IFN_OK, 0, NULL);
    if (!ifn_infer_lock(&m->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "model busy");
    if (m->children) {
        ifn_infer_unlock(&m->busy);
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "model has sessions");
    }
    m->state = IFN_HANDLE_CLOSING;
    ifn_status rc = cleanup(m);
    if (rc) {
        ifn_infer_unlock(&m->busy);
        return ifn_infer_model_native_error(m, e, rc, IFN_STAGE_CLOSE);
    }
    ifn_options a = m->budget.upstream;
    ifn_infer_free(&a, m);
    *ptr = NULL;
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}

ifn_status ifn_infer_release_session(ifn_infer_session **ptr, ifn_infer_error_v1 *e,
                                     ifn_infer_session_cleanup cleanup) {
    if (!ptr)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE, "missing handle pointer");
    ifn_infer_session *s = *ptr;
    if (!s)
        return ifn_infer_error(e, IFN_OK, 0, NULL);
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "session busy");
    if (s->children || s->batch) {
        ifn_infer_unlock(&s->busy);
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "session has requests");
    }
    ifn_infer_model *m = s->model;
    if (!ifn_infer_lock(&m->busy)) {
        ifn_infer_unlock(&s->busy);
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "model busy");
    }
    uint32_t previous = s->state;
    s->state = IFN_HANDLE_CLOSING;
    ifn_status rc = cleanup(s, previous);
    if (rc) {
        ifn_infer_unlock(&m->busy);
        ifn_infer_unlock(&s->busy);
        return ifn_infer_model_native_error(m, e, rc, IFN_STAGE_CLOSE);
    }
    m->children--;
    ifn_infer_free(&m->allocator, s);
    *ptr = NULL;
    ifn_infer_unlock(&m->busy);
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}
