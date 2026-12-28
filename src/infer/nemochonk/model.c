/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "request.h"

static ifn_status ifn_nano_model_release(ifn_infer_model *model) {
    ifn_nano_model_owner *owner = (ifn_nano_model_owner *)model;
    ifn_nano_close(&owner->checkpoint);
    ifn_nano_vocab_close(owner->vocab);
    return IFN_OK;
}

ifn_status IFN_INFER_CALL ifn_nano_model_close_v1(ifn_infer_model **model,
                                                  ifn_infer_error_v1 *err) {
    return ifn_infer_release_model(model, err, ifn_nano_model_release);
}

ifn_status ifn_nano_model_close(ifn_infer_model **model) {
    return ifn_nano_model_close_v1(model, NULL);
}

static ifn_status ifn_nano_allocate_model(const ifn_infer_model_config_v1 *cfg,
                                          ifn_infer_model **out) {
    ifn_options options;
    ifn_status rc = ifn_infer_resolve_allocator(cfg->allocator, &options);
    return rc ? rc : ifn_infer_allocate_model(cfg, &options, sizeof(ifn_nano_model_owner), out);
}

/* Caller owns the unpublished handle or holds the gate. Publish only
 * after the vocabulary and every checkpoint file have passed admission. */
static ifn_status ifn_nano_load_model(ifn_infer_model *model, const char *root, size_t context,
                                      bool chat) {
    ifn_nano_model_owner *owner = (ifn_nano_model_owner *)model;
    ifn_status rc = IFN_OK;
    if (chat)
        rc = ifn_nano_vocab_open(root, &model->allocator, &owner->vocab);
    if (!rc)
        rc = ifn_nano_open(root, context, &model->allocator, &owner->checkpoint);
    if (rc) {
        ifn_nano_vocab_close(owner->vocab);
        owner->vocab = NULL;
    }
    model->state = rc ? IFN_HANDLE_FAILED : IFN_HANDLE_READY;
    return rc;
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
    ifn_infer_model_config_v1 cfg = {0};
    cfg.allocator = allocator;
    cfg.max_owned_host_bytes = limit;
    ifn_infer_model *model = NULL;
    if (!status)
        status = ifn_nano_allocate_model(&cfg, &model);
    if (!status)
        status = ifn_nano_load_model(model, root, context, chat);
    if (status)
        (void)ifn_nano_model_close(&model);
    else
        *out = model;
    return status;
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

#define IFN_NANO_MODEL_FEATURES                                                                    \
    (IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_TEXT_CHAT | IFN_INFER_CAP_PREFILL_PROGRESS)

static ifn_status ifn_nano_validation(ifn_infer_error_v1 *err, ifn_status rc) {
    return ifn_infer_error(err, rc, IFN_STAGE_VALIDATE, rc ? ifn_status_string(rc) : NULL);
}

ifn_status IFN_INFER_CALL ifn_nano_model_create(const ifn_infer_model_config_v1 *cfg,
                                                ifn_infer_model **out, ifn_infer_error_v1 *err) {
    if (!out)
        return ifn_nano_validation(err, IFN_INVALID_ARGUMENT);
    *out = NULL;
    ifn_status rc = ifn_infer_input(cfg, sizeof *cfg);
    if (!rc)
        rc = ifn_infer_no_extensions(cfg->extensions);
    if (!rc &&
        (!ifn_infer_equal(cfg->weight_profile, IFN_NANO_WEIGHT_PROFILE) || cfg->device_id.bytes ||
         cfg->device_id.data || (cfg->required_features & ~IFN_NANO_MODEL_FEATURES)))
        rc = IFN_UNSUPPORTED;
    if (!rc)
        rc = ifn_nano_allocate_model(cfg, out);
    if (!rc)
        ((ifn_nano_model_owner *)*out)->provider_model = true;
    return ifn_nano_validation(err, rc);
}

static bool ifn_nano_provider_model(const ifn_infer_model *model) {
    return model && ((const ifn_nano_model_owner *)model)->provider_model;
}

static ifn_status ifn_nano_source(const ifn_infer_source_v1 *source) {
    ifn_status rc = ifn_infer_input(source, sizeof *source);
    if (rc)
        return rc;
    if (!ifn_infer_equal(source->format_id, IFN_NANO_FORMAT))
        return IFN_UNSUPPORTED;
    if (!source->directory.bytes || !ifn_infer_span(source->directory, 4000) ||
        memchr(source->directory.data, 0, (size_t)source->directory.bytes))
        return IFN_INVALID_ARGUMENT;
    return IFN_OK;
}

ifn_status IFN_INFER_CALL ifn_nano_model_plan(ifn_infer_model *model,
                                              const ifn_infer_source_v1 *source,
                                              ifn_infer_memory_plan_v1 *out,
                                              ifn_infer_error_v1 *err) {
    ifn_status rc = ifn_nano_provider_model(model) ? ifn_nano_source(source) : IFN_INVALID_ARGUMENT;
    if (rc)
        return ifn_nano_validation(err, rc);
    if (!ifn_infer_lock(&model->busy))
        return ifn_nano_validation(err, IFN_BUSY);
    ifn_nano_config config;
    rc = ifn_nano_configure(8192, 1, &config);
    if (!rc) {
        ifn_infer_memory_plan_v1 plan = {.mapped_file_bytes = config.mapped_bytes,
                                         .unknown_fields = IFN_INFER_MEMORY_UNKNOWN_HOST};
        rc = ifn_infer_output(out, &plan, sizeof plan);
    }
    ifn_infer_unlock(&model->busy);
    return ifn_nano_validation(err, rc);
}

ifn_status IFN_INFER_CALL ifn_nano_model_load(ifn_infer_model *model,
                                              const ifn_infer_source_v1 *source,
                                              ifn_infer_error_v1 *err) {
    ifn_status rc = ifn_nano_provider_model(model) ? ifn_nano_source(source) : IFN_INVALID_ARGUMENT;
    if (rc)
        return ifn_nano_validation(err, rc);
    if (!ifn_infer_lock(&model->busy))
        return ifn_nano_validation(err, IFN_BUSY);
    if (model->state != IFN_HANDLE_CREATED)
        rc = IFN_INFER_INVALID_STATE;
    else {
        char root[4001];
        size_t bytes = (size_t)source->directory.bytes;
        memcpy(root, source->directory.data, bytes);
        root[bytes] = 0;
        rc = ifn_nano_load_model(model, root, 8192, true);
    }
    ifn_infer_unlock(&model->busy);
    return ifn_infer_error(err, rc, IFN_STAGE_LOAD, rc ? ifn_status_string(rc) : NULL);
}

ifn_status IFN_INFER_CALL ifn_nano_model_info(ifn_infer_model *model, ifn_infer_model_info_v1 *out,
                                              ifn_infer_error_v1 *err) {
    if (!ifn_nano_provider_model(model))
        return ifn_nano_validation(err, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&model->busy))
        return ifn_nano_validation(err, IFN_BUSY);
    ifn_nano_config config;
    ifn_status rc = ifn_nano_configure(8192, 1, &config);
    if (!rc) {
        ifn_infer_model_info_v1 info = {.state = model->state,
                                        .max_prepared_sessions = 1,
                                        .supported_features = IFN_NANO_MODEL_FEATURES,
                                        .max_context_tokens = config.context,
                                        .max_messages = 1024,
                                        .max_input_bytes = 65536,
                                        .max_event_bytes = 65536,
                                        .model_id = ifn_infer_text(config.repository),
                                        .resolved_weight_profile =
                                            ifn_infer_text(IFN_NANO_WEIGHT_PROFILE)};
        if (model->state == IFN_HANDLE_READY) {
            info.enabled_features = info.supported_features;
            info.tokenizer_id = ifn_infer_text(config.tokenizer_digest);
            info.template_id = ifn_infer_text("tekken-v15-plain");
        }
        rc = ifn_infer_output(out, &info, sizeof info);
    }
    ifn_infer_unlock(&model->busy);
    return ifn_nano_validation(err, rc);
}
