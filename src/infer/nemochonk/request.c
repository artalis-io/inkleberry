/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "request.h"

static ifn_status ifn_nano_model_release(ifn_infer_model *model) {
    ifn_nano_model_owner *owner = (ifn_nano_model_owner *)model;
    ifn_nano_close(&owner->checkpoint);
    ifn_nano_vocab_close(owner->vocab);
    return IFN_OK;
}

ifn_status ifn_nano_model_close(ifn_infer_model **model) {
    return ifn_infer_release_model(model, NULL, ifn_nano_model_release);
}

static ifn_status ifn_nano_open_model(const char *root, size_t context,
                                      ifn_infer_allocator allocator, uint64_t limit, bool chat,
                                      ifn_infer_model **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!root || !*root)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_config config;
    ifn_status status = ifn_nano_configure(context, 1, &config);
    ifn_options options;
    if (!status)
        status = ifn_infer_resolve_allocator(allocator, &options);
    ifn_infer_model_config_v1 cfg = {0};
    cfg.max_owned_host_bytes = limit;
    ifn_infer_model *model = NULL;
    if (!status)
        status = ifn_infer_allocate_model(&cfg, &options, sizeof(ifn_nano_model_owner), &model);
    if (status)
        return status;
    ifn_nano_model_owner *owner = (ifn_nano_model_owner *)model;
    if (chat)
        status = ifn_nano_vocab_open(root, &model->allocator, &owner->vocab);
    if (!status)
        status = ifn_nano_open(root, context, &model->allocator, &owner->checkpoint);
    if (status) {
        (void)ifn_nano_model_close(&model);
        return status;
    }
    model->state = IFN_HANDLE_READY;
    *out = model;
    return IFN_OK;
}

ifn_status ifn_nano_model_open(const char *root, size_t context, ifn_infer_allocator allocator,
                               uint64_t limit, ifn_infer_model **out) {
    return ifn_nano_open_model(root, context, allocator, limit, false, out);
}

ifn_status ifn_nano_chat_model_open(const char *root, size_t context, ifn_infer_allocator allocator,
                                    uint64_t limit, ifn_infer_model **out) {
    return ifn_nano_open_model(root, context, allocator, limit, true, out);
}

const ifn_nano_checkpoint *ifn_nano_admitted(const ifn_infer_model *model) {
    return &((const ifn_nano_model_owner *)model)->checkpoint;
}

ifn_status ifn_nano_session_options(const ifn_infer_model *model,
                                    const ifn_infer_session_config_v1 *cfg, const char *profile) {
    ifn_status rc = ifn_infer_input(cfg, sizeof *cfg);
    if (!rc)
        rc = ifn_infer_no_extensions(cfg->extensions);
    if (rc)
        return rc;
    if (model->state != IFN_HANDLE_READY)
        return IFN_INFER_NOT_READY;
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
    return ifn_infer_release_session(session, NULL, ifn_nano_cleanup);
}

ifn_status ifn_nano_generate(ifn_infer_request *request, ifn_infer_generation *run) {
    ifn_nano_session *owner = (ifn_nano_session *)request->session;
    for (size_t i = 0; i < run->token_count; i++) {
        bool last = i + 1 == run->token_count;
        ifn_status status =
            owner->step(request, (uint32_t)run->tokens[i], last ? owner->logits : NULL);
        if (status)
            return status;
        ifn_infer_request_prefilled(request, i + 1);
    }
    for (size_t i = 0; i < run->max_output_tokens; i++) {
        if (ifn_infer_request_cancelled(request))
            return IFN_CANCELLED;
        int32_t best = 0;
        for (int32_t id = 1; id < 262144; id++)
            if (owner->logits[id] > owner->logits[best])
                best = id;
        run->eos = best == 2;
        if (!ifn_infer_request_token_event(request, best) || run->eos ||
            i + 1 == run->max_output_tokens)
            break;
        ifn_status status = owner->step(request, (uint32_t)best, owner->logits);
        if (status)
            return status;
    }
    /* Publication owns cancellation and callback error cleanup. Let it
     * preserve the primary status if resetting the session also fails. */
    if (request->callback_status || ifn_infer_request_cancelled(request))
        return IFN_OK;
    return owner->executor.reset(request->session);
}

ifn_status ifn_nano_request_run(ifn_infer_request *request, ifn_infer_emit_fn emit, void *context,
                                ifn_infer_error_v1 *err) {
    if (!request || !request->session)
        return IFN_INVALID_ARGUMENT;
    const ifn_nano_session *owner = (const ifn_nano_session *)request->session;
    return ifn_infer_request_execute(request, emit, context, err, &owner->executor);
}

ifn_status ifn_nano_request_create(ifn_infer_session *session, const ifn_infer_input_v1 *input,
                                   const ifn_infer_request_config_v1 *cfg, ifn_infer_request **out,
                                   ifn_infer_error_v1 *err) {
    return ifn_infer_request_create_tokens(session, input, cfg, 262144, out, err);
}
