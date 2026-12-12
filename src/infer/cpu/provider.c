/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "provider.h"

ifn_infer_bytes ifn_cpu_abi_text(const char *s) {
    return (ifn_infer_bytes){s, strlen(s)};
}

bool ifn_cpu_abi_equal(ifn_infer_bytes value, const char *s) {
    return value.data && value.bytes == strlen(s) &&
           memcmp(value.data, s, (size_t)value.bytes) == 0;
}

bool ifn_cpu_abi_empty(ifn_infer_array value) {
    return !value.data && !value.count && !value.stride && !value.reserved;
}

bool ifn_cpu_abi_input(const ifn_infer_in *hdr, size_t size) {
    return hdr && hdr->struct_size >= size && hdr->struct_size <= IFN_INFER_RECORD_MAX_BYTES &&
           !hdr->flags;
}

static bool ifn_cpu_abi_output(const ifn_infer_out *hdr, size_t size) {
    return hdr && hdr->struct_size >= size && hdr->struct_size <= IFN_INFER_RECORD_MAX_BYTES;
}

ifn_status ifn_cpu_abi_copy(ifn_infer_out *out, ifn_infer_out *record, size_t size) {
    if (!ifn_cpu_abi_output(out, size))
        return IFN_INVALID_ARGUMENT;
    record->struct_size = out->struct_size;
    record->written_size = (uint32_t)size;
    memcpy(out, record, size);
    return IFN_OK;
}

ifn_status ifn_cpu_abi_status(ifn_infer_error_v1 *err, ifn_status status, uint32_t stage) {
    if (err) {
        ifn_infer_error_v1 value = {0};
        value.status = status;
        value.stage = status ? stage : IFN_STAGE_NONE;
        if (status) {
            static const char message[] = "CPU provider operation failed";
            memcpy(value.message, message, sizeof message);
            value.message_bytes = sizeof message - 1;
        }
        (void)ifn_cpu_abi_copy(&err->hdr, &value.hdr, sizeof value);
    }
    return status;
}

bool ifn_cpu_abi_lock(atomic_flag *lock) {
    return !atomic_flag_test_and_set_explicit(lock, memory_order_acquire);
}

void ifn_cpu_abi_unlock(atomic_flag *lock) {
    atomic_flag_clear_explicit(lock, memory_order_release);
}

void *ifn_cpu_abi_alloc(const ifn_infer_model *model, size_t bytes) {
    return model->alloc.allocate(model->alloc.context, bytes);
}

void ifn_cpu_abi_free(const ifn_infer_model *model, void *value) {
    if (value)
        model->alloc.release(model->alloc.context, value);
}

static ifn_status ifn_cpu_abi_backend(ifn_infer_backend_info_v1 *out, ifn_infer_error_v1 *err) {
    ifn_infer_backend_info_v1 value = {0};
    value.backend_id = ifn_cpu_abi_text("artalis.inkleberry.cpu");
    value.engine_revision = ifn_cpu_abi_text(IFN_CPU_SCALAR_PROFILE);
    value.compiled_features = IFN_CPU_FEATURES;
    value.pointer_bits = 64;
    value.limit_scope = IFN_LIMIT_PROVIDER_PROCESS;
    value.max_prepared_sessions = 1;
    value.max_active_runs = 1;
    return ifn_cpu_abi_status(err,
                              ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value),
                              IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_defaults(uint32_t kind, void *out, ifn_infer_error_v1 *err) {
    const ifn_infer_model_config_v1 model = {
        .device_id = {"cpu", 3},
        .weight_profile = {IFN_CPU_SCALAR_PROFILE, sizeof IFN_CPU_SCALAR_PROFILE - 1},
        .max_owned_host_bytes = UINT64_MAX};
    const ifn_infer_session_config_v1 session = {
        .context_tokens = 128,
        .max_owned_host_bytes = UINT64_MAX,
        .execution_profile = {IFN_CPU_SCALAR_PROFILE, sizeof IFN_CPU_SCALAR_PROFILE - 1}};
    const ifn_infer_request_config_v1 request = {
        .max_output_tokens = 16, .top_p = 1.0f, .output_kind = IFN_OUTPUT_RAW_TOKENS};
    const void *value = kind == IFN_DEFAULT_MODEL     ? (const void *)&model
                        : kind == IFN_DEFAULT_SESSION ? (const void *)&session
                        : kind == IFN_DEFAULT_REQUEST ? (const void *)&request
                                                      : NULL;
    size_t size = kind == IFN_DEFAULT_MODEL     ? sizeof model
                  : kind == IFN_DEFAULT_SESSION ? sizeof session
                                                : sizeof request;
    ifn_infer_in *hdr = out;
    if (!value || !hdr || hdr->struct_size < size || hdr->struct_size > IFN_INFER_RECORD_MAX_BYTES)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    uint32_t capacity = hdr->struct_size;
    memcpy(out, value, size);
    hdr->struct_size = capacity;
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

static void *ifn_cpu_abi_budget_allocate(void *context, size_t bytes);
static void ifn_cpu_abi_budget_release(void *context, void *value);

static void *ifn_cpu_abi_budget_allocate(void *context, size_t bytes) {
    ifn_infer_model *model = context;
    size_t total;
    if (!ifn_size_add(bytes, sizeof(ifn_cpu_abi_charge), &total))
        return NULL;
    uint_fast64_t live = atomic_load_explicit(&model->owned, memory_order_relaxed);
    do {
        if (total > model->host_limit - live)
            return NULL;
    } while (!atomic_compare_exchange_weak_explicit(&model->owned, &live, live + total,
                                                    memory_order_relaxed, memory_order_relaxed));
    ifn_cpu_abi_charge *allocation = model->upstream.allocate(model->upstream.context, total);
    if (!allocation) {
        atomic_fetch_sub_explicit(&model->owned, total, memory_order_relaxed);
        return NULL;
    }
    allocation->bytes = total;
    return allocation + 1;
}

static void ifn_cpu_abi_budget_release(void *context, void *value) {
    ifn_infer_model *model = context;
    ifn_cpu_abi_charge *allocation = (ifn_cpu_abi_charge *)value - 1;
    size_t total = allocation->bytes;
    model->upstream.release(model->upstream.context, allocation);
    atomic_fetch_sub_explicit(&model->owned, total, memory_order_relaxed);
}

static ifn_status ifn_cpu_abi_model_create(const ifn_infer_model_config_v1 *cfg,
                                           ifn_infer_model **out, ifn_infer_error_v1 *err) {
    if (!out)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    *out = NULL;
    if (!cfg || !ifn_cpu_abi_input(&cfg->hdr, sizeof *cfg))
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_equal(cfg->device_id, "cpu") ||
        !ifn_cpu_abi_equal(cfg->weight_profile, IFN_CPU_SCALAR_PROFILE) ||
        (cfg->required_features & ~IFN_CPU_FEATURES) || !ifn_cpu_abi_empty(cfg->extensions))
        return ifn_cpu_abi_status(err, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    if (cfg->max_owned_host_bytes < sizeof(ifn_infer_model))
        return ifn_cpu_abi_status(err, IFN_LIMIT, IFN_STAGE_VALIDATE);
    ifn_options options = IFN_OPTIONS_INIT;
    options.context = cfg->allocator.context;
    options.allocate = cfg->allocator.allocate;
    options.release = cfg->allocator.release;
    ifn_options upstream;
    ifn_status status = ifn_options_resolve(&options, &upstream);
    if (status)
        return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
    ifn_infer_model *model = upstream.allocate(upstream.context, sizeof *model);
    if (!model)
        return ifn_cpu_abi_status(err, IFN_OUT_OF_MEMORY, IFN_STAGE_VALIDATE);
    *model = (ifn_infer_model){0};
    model->upstream = upstream;
    model->alloc = (ifn_options)IFN_OPTIONS_INIT;
    model->alloc.context = model;
    model->alloc.allocate = ifn_cpu_abi_budget_allocate;
    model->alloc.release = ifn_cpu_abi_budget_release;
    model->host_limit = cfg->max_owned_host_bytes;
    atomic_init(&model->owned, sizeof *model);
    atomic_flag_clear(&model->lock);
    *out = model;
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

static ifn_status ifn_cpu_abi_source(const ifn_infer_source_v1 *src, char path[4096]) {
    static const char filename[] = "/model-00001-of-00001.safetensors";
    if (!src || !ifn_cpu_abi_input(&src->hdr, sizeof *src) ||
        !ifn_cpu_abi_equal(src->format_id, "inkling-safetensors") || !src->directory.data ||
        !src->directory.bytes || src->directory.bytes > 4096 - sizeof filename ||
        memchr(src->directory.data, 0, (size_t)src->directory.bytes))
        return IFN_INVALID_ARGUMENT;
    memcpy(path, src->directory.data, (size_t)src->directory.bytes);
    memcpy(path + src->directory.bytes, filename, sizeof filename);
    return IFN_OK;
}

static ifn_status ifn_cpu_abi_model_plan(ifn_infer_model *model, const ifn_infer_source_v1 *src,
                                         ifn_infer_memory_plan_v1 *out, ifn_infer_error_v1 *err) {
    char path[4096];
    ifn_status status = model ? ifn_cpu_abi_source(src, path) : IFN_INVALID_ARGUMENT;
    ifn_infer_memory_plan_v1 value = {0};
    if (!status) {
        value.owned_host_bytes = atomic_load_explicit(&model->owned, memory_order_relaxed);
        value.unknown_fields = IFN_INFER_MEMORY_UNKNOWN_MAPPED | IFN_INFER_MEMORY_UNKNOWN_HOST;
        status = ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value);
    }
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_model_load(ifn_infer_model *model, const ifn_infer_source_v1 *src,
                                         ifn_infer_error_v1 *err) {
    char path[4096];
    ifn_status status = model ? ifn_cpu_abi_source(src, path) : IFN_INVALID_ARGUMENT;
    if (status)
        return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&model->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_LOAD);
    if (model->checkpoint)
        status = IFN_INFER_INVALID_STATE;
    else {
        ifn_inkling_checkpoint *checkpoint = NULL;
        status = ifn_inkling_checkpoint_open(path, NULL, &model->alloc, &checkpoint);
        if (!status)
            status = ifn_cpu_model_bind(checkpoint, &model->weights);
        if (!status)
            model->checkpoint = checkpoint;
        else
            ifn_inkling_checkpoint_close(checkpoint);
    }
    ifn_cpu_abi_unlock(&model->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_LOAD);
}

static ifn_status ifn_cpu_abi_model_info(ifn_infer_model *model, ifn_infer_model_info_v1 *out,
                                         ifn_infer_error_v1 *err) {
    if (!model)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&model->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_model_info_v1 value = {0};
    value.state = model->checkpoint ? IFN_HANDLE_READY : IFN_HANDLE_CREATED;
    value.supported_features = value.enabled_features = IFN_CPU_FEATURES;
    value.max_prepared_sessions = 1;
    value.max_context_tokens = 1048576;
    value.max_input_bytes = 1048576 * sizeof(uint32_t);
    value.max_event_bytes = sizeof(int32_t);
    value.model_id = ifn_cpu_abi_text("inkling-2-mini");
    value.resolved_weight_profile = ifn_cpu_abi_text(IFN_CPU_SCALAR_PROFILE);
    value.resolved_device_id = ifn_cpu_abi_text("cpu");
    ifn_status status = ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value);
    ifn_cpu_abi_unlock(&model->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_model_close(ifn_infer_model **handle, ifn_infer_error_v1 *err) {
    if (!handle)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE);
    ifn_infer_model *model = *handle;
    if (model) {
        if (!ifn_cpu_abi_lock(&model->lock))
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        if (model->sessions) {
            ifn_cpu_abi_unlock(&model->lock);
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        }
        ifn_inkling_checkpoint_close(model->checkpoint);
        model->upstream.release(model->upstream.context, model);
        *handle = NULL;
    }
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

static ifn_status ifn_cpu_abi_session_create(ifn_infer_model *model,
                                             const ifn_infer_session_config_v1 *cfg,
                                             ifn_infer_session **out, ifn_infer_error_v1 *err) {
    if (!out)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    *out = NULL;
    if (!model || !cfg || !ifn_cpu_abi_input(&cfg->hdr, sizeof *cfg))
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    const ifn_cpu_profile *profile =
        cfg->execution_profile.bytes > SIZE_MAX
            ? NULL
            : ifn_cpu_profile_find(cfg->execution_profile.data,
                                   (size_t)cfg->execution_profile.bytes);
    if (!profile || !ifn_cpu_abi_empty(cfg->extensions))
        return ifn_cpu_abi_status(err, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    size_t plan = 0;
    ifn_status status = cfg->context_tokens > SIZE_MAX
                            ? IFN_LIMIT
                            : ifn_cpu_lane_bytes((size_t)cfg->context_tokens, &plan);
    if (status)
        return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
    if (!ifn_size_add(plan,
                      sizeof(ifn_infer_session) + IFN_INKLING_VOCAB * sizeof(float) +
                          3 * sizeof(ifn_cpu_abi_charge),
                      &plan))
        return ifn_cpu_abi_status(err, IFN_LIMIT, IFN_STAGE_VALIDATE);
    if (plan > cfg->max_owned_host_bytes)
        return ifn_cpu_abi_status(err, IFN_LIMIT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&model->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_PREPARE);
    if (!model->checkpoint)
        status = IFN_INFER_NOT_READY;
    else if (model->sessions)
        status = IFN_BUSY;
    else {
        ifn_infer_session *session = ifn_cpu_abi_alloc(model, sizeof *session);
        if (!session)
            status = IFN_OUT_OF_MEMORY;
        else {
            *session = (ifn_infer_session){.model = model,
                                           .context = (size_t)cfg->context_tokens,
                                           .plan = plan,
                                           .profile = profile,
                                           .host_limit = cfg->max_owned_host_bytes};
            atomic_flag_clear(&session->lock);
            ++model->sessions;
            *out = session;
        }
    }
    ifn_cpu_abi_unlock(&model->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_PREPARE);
}

static ifn_status ifn_cpu_abi_session_plan(ifn_infer_session *s, ifn_infer_memory_plan_v1 *out,
                                           ifn_infer_error_v1 *err) {
    if (!s)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_memory_plan_v1 value = {.owned_host_bytes = s->plan};
    return ifn_cpu_abi_status(err,
                              ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value),
                              IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_session_prepare(ifn_infer_session *s, ifn_infer_error_v1 *err) {
    if (!s)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_PREPARE);
    ifn_status status = s->lane ? IFN_INFER_INVALID_STATE : IFN_OK;
    if (!status) {
        s->logits = ifn_cpu_abi_alloc(s->model, IFN_INKLING_VOCAB * sizeof(float));
        status = s->logits ? ifn_cpu_lane_create(&s->model->weights, s->context, &s->model->alloc,
                                                 s->profile, &s->lane)
                           : IFN_OUT_OF_MEMORY;
        if (status) {
            ifn_cpu_abi_free(s->model, s->logits);
            s->logits = NULL;
        }
    }
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_PREPARE);
}

static ifn_status ifn_cpu_abi_session_info(ifn_infer_session *s, ifn_infer_session_info_v1 *out,
                                           ifn_infer_error_v1 *err) {
    if (!s)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_session_info_v1 value = {.state = s->lane ? IFN_HANDLE_READY : IFN_HANDLE_CREATED,
                                       .max_active_runs = 1,
                                       .context_tokens = s->context,
                                       .enabled_features = IFN_CPU_FEATURES,
                                       .resolved_execution_profile =
                                           ifn_cpu_abi_text(s->profile->name)};
    ifn_status status = ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value);
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_session_clear(ifn_infer_session *s, ifn_infer_error_v1 *err) {
    if (!s)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_status status = s->batch ? IFN_BUSY : s->lane ? IFN_OK : IFN_INFER_NOT_READY;
    if (!status)
        ifn_cpu_lane_reset(s->lane);
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_session_close(ifn_infer_session **handle, ifn_infer_error_v1 *err) {
    if (!handle)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE);
    ifn_infer_session *s = *handle;
    if (s) {
        if (!ifn_cpu_abi_lock(&s->lock))
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        ifn_infer_model *model = s->model;
        if (s->requests || s->batch || !ifn_cpu_abi_lock(&model->lock)) {
            ifn_cpu_abi_unlock(&s->lock);
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        }
        ifn_cpu_lane_destroy(s->lane);
        ifn_cpu_abi_free(model, s->logits);
        ifn_cpu_abi_free(model, s);
        --model->sessions;
        ifn_cpu_abi_unlock(&model->lock);
        *handle = NULL;
    }
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

static ifn_status ifn_cpu_abi_query(uint64_t id, uint32_t version, const void **out,
                                    ifn_infer_error_v1 *err) {
    if (!out)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    *out = NULL;
    if (id != IFN_INFER_EXT_BATCH_API || version > 1)
        return ifn_cpu_abi_status(err, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    *out = &ifn_cpu_abi_batch_table;
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

static const ifn_infer_api_v1 ifn_cpu_abi_table = {
    sizeof(ifn_infer_api_v1),     IFN_INFER_ABI_MAJOR,
    IFN_INFER_ABI_MINOR,          0,
    ifn_cpu_abi_backend,          ifn_cpu_abi_defaults,
    ifn_cpu_abi_model_create,     ifn_cpu_abi_model_plan,
    ifn_cpu_abi_model_load,       ifn_cpu_abi_model_info,
    ifn_cpu_abi_model_close,      ifn_cpu_abi_session_create,
    ifn_cpu_abi_session_plan,     ifn_cpu_abi_session_prepare,
    ifn_cpu_abi_session_info,     ifn_cpu_abi_session_clear,
    ifn_cpu_abi_session_close,    ifn_cpu_abi_request_create,
    ifn_cpu_abi_request_run,      ifn_cpu_abi_request_cancel,
    ifn_cpu_abi_request_progress, ifn_cpu_abi_request_result,
    ifn_cpu_abi_request_close,    ifn_cpu_abi_query};

ifn_status IFN_INFER_CALL ifn_infer_get_api(uint32_t major, uint32_t minor, const void **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (sizeof(void *) != 8 || major != IFN_INFER_ABI_MAJOR || minor > IFN_INFER_ABI_MINOR)
        return IFN_INFER_ABI_MISMATCH;
    *out = &ifn_cpu_abi_table;
    return IFN_OK;
}
