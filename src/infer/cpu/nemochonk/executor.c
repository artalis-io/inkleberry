/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "executor.h"
#include "cpu/nemochonk/lane.h"

typedef struct {
    ifn_infer_model base;
    ifn_nano_checkpoint checkpoint;
} ifn_nano_model_owner;

typedef struct {
    ifn_infer_session base;
    ifn_nano_lane *lane;
    float logits[262144];
} ifn_nano_session_owner;

static ifn_status ifn_nano_model_release(ifn_infer_model *model) {
    ifn_nano_close(&((ifn_nano_model_owner *)model)->checkpoint);
    return IFN_OK;
}

ifn_status ifn_nano_model_close(ifn_infer_model **model) {
    return ifn_infer_release_model(model, NULL, ifn_nano_model_release);
}

ifn_status ifn_nano_model_open(const char *root, size_t context, ifn_infer_allocator allocator,
                               uint64_t limit, ifn_infer_model **out) {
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
    status = ifn_nano_open(root, context, &model->allocator,
                           &((ifn_nano_model_owner *)model)->checkpoint);
    if (status) {
        (void)ifn_nano_model_close(&model);
        return status;
    }
    model->state = IFN_HANDLE_READY;
    *out = model;
    return IFN_OK;
}

static ifn_status ifn_nano_session_release(ifn_infer_session *session, uint32_t previous) {
    (void)previous;
    ifn_nano_lane_destroy(((ifn_nano_session_owner *)session)->lane);
    return IFN_OK;
}

ifn_status ifn_nano_session_close(ifn_infer_session **session) {
    return ifn_infer_release_session(session, NULL, ifn_nano_session_release);
}

ifn_status ifn_nano_session_open(ifn_infer_model *model, uint64_t limit, ifn_infer_session **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!model)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_infer_lock(&model->busy))
        return IFN_BUSY;
    const ifn_nano_checkpoint *checkpoint = &((ifn_nano_model_owner *)model)->checkpoint;
    ifn_infer_session_config_v1 cfg = {0};
    cfg.context_tokens = checkpoint->config.context;
    cfg.max_owned_host_bytes = limit;
    ifn_infer_session *s = NULL;
    ifn_status status =
        ifn_infer_attach_session_locked(model, &cfg, sizeof(ifn_nano_session_owner), &s);
    if (!status) {
        s->profile = "nano-cpu-ordered-v1";
        s->state = IFN_HANDLE_READY;
        *out = s;
    }
    ifn_infer_unlock(&model->busy);
    return status;
}

static ifn_status ifn_nano_begin(ifn_infer_request *request) {
    ifn_nano_session_owner *owner = (ifn_nano_session_owner *)request->session;
    const ifn_nano_model_owner *model = (const ifn_nano_model_owner *)owner->base.model;
    if (owner->lane)
        return IFN_OK;
    return ifn_nano_lane_create(&model->checkpoint, &owner->base.allocator, &owner->lane);
}

static ifn_status ifn_nano_reset(ifn_infer_session *session) {
    ifn_nano_lane_reset(((ifn_nano_session_owner *)session)->lane);
    return IFN_OK;
}

static ifn_status ifn_nano_generate(ifn_infer_request *request, ifn_infer_generation *run) {
    ifn_nano_session_owner *owner = (ifn_nano_session_owner *)request->session;
    for (size_t i = 0; i < run->token_count; i++) {
        bool last = i + 1 == run->token_count;
        ifn_status status =
            ifn_nano_step(owner->lane, (uint32_t)run->tokens[i], last ? owner->logits : NULL,
                          last ? 262144u : 0, ifn_infer_request_cancelled, request, NULL, NULL);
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
        ifn_status status = ifn_nano_step(owner->lane, (uint32_t)best, owner->logits, 262144,
                                          ifn_infer_request_cancelled, request, NULL, NULL);
        if (status)
            return status;
    }
    return ifn_nano_reset(request->session);
}

ifn_status ifn_nano_request_run(ifn_infer_request *request, ifn_infer_emit_fn emit, void *context,
                                ifn_infer_error_v1 *err) {
    static const ifn_infer_executor executor = {ifn_nano_begin, ifn_nano_generate, ifn_nano_reset,
                                                true};
    return ifn_infer_request_execute(request, emit, context, err, &executor);
}

ifn_status ifn_nano_request_create(ifn_infer_session *session, const ifn_infer_input_v1 *input,
                                   const ifn_infer_request_config_v1 *cfg, ifn_infer_request **out,
                                   ifn_infer_error_v1 *err) {
    return ifn_infer_request_create_tokens(session, input, cfg, 262144, out, err);
}
