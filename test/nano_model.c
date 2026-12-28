/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer/nemochonk/request.h"
#include <stdlib.h>

typedef struct {
    size_t calls, live;
    bool deny;
} ifn_model_heap;

static void *IFN_INFER_CALL ifn_model_alloc(void *context, size_t n) {
    ifn_model_heap *heap = context;
    heap->calls++;
    void *p = heap->deny ? NULL : malloc(n);
    if (p)
        heap->live++;
    return p;
}

static void IFN_INFER_CALL ifn_model_free(void *context, void *p) {
    if (p)
        ((ifn_model_heap *)context)->live--;
    free(p);
}

static int ifn_model_checks(const ifn_infer_api_v1 *api, ifn_model_heap *heap,
                            ifn_infer_model **model) {
    ifn_infer_model_config_v1 cfg;
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(cfg);
    IFN_INFER_INIT(error);
    if (api->defaults(IFN_DEFAULT_MODEL, &cfg, &error))
        return 1;
    cfg.allocator = (ifn_infer_allocator){heap, ifn_model_alloc, ifn_model_free};
    cfg.weight_profile = ifn_infer_text("other");
    if (api->model_create(&cfg, model, &error) != IFN_UNSUPPORTED || *model || heap->calls)
        return 1;
    cfg.weight_profile = ifn_infer_text(IFN_NANO_WEIGHT_PROFILE);
    cfg.required_features = IFN_INFER_CAP_SPECULATION;
    if (api->model_create(&cfg, model, &error) != IFN_UNSUPPORTED || *model || heap->calls)
        return 1;
    cfg.required_features = IFN_INFER_CAP_TEXT_CHAT;
    cfg.device_id = ifn_infer_text("0");
    if (api->model_create(&cfg, model, &error) != IFN_UNSUPPORTED || *model || heap->calls)
        return 1;
    cfg.device_id = (ifn_infer_bytes){0};
    heap->deny = true;
    if (api->model_create(&cfg, model, &error) != IFN_OUT_OF_MEMORY || *model || heap->live)
        return 1;
    heap->deny = false;
    if (api->model_create(&cfg, model, &error) || !*model || error.status || heap->live != 1)
        return 1;
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    if (api->model_info(*model, &info, &error) || info.state != IFN_HANDLE_CREATED ||
        info.enabled_features || info.fingerprint_verified || info.tokenizer_id.bytes ||
        info.max_context_tokens != 8192 || info.max_prepared_sessions != 1 ||
        !(info.supported_features & IFN_INFER_CAP_TEXT_CHAT))
        return 1;
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    source.directory = (ifn_infer_bytes){"bad\0path", 8};
    source.format_id = ifn_infer_text(IFN_NANO_FORMAT);
    if (api->model_load(*model, &source, &error) != IFN_INVALID_ARGUMENT ||
        error.stage != IFN_STAGE_VALIDATE)
        return 1;
    source.directory = ifn_infer_text("absent-nano-fixture");
    source.format_id = ifn_infer_text("unknown");
    if (api->model_load(*model, &source, &error) != IFN_UNSUPPORTED)
        return 1;
    source.format_id = ifn_infer_text(IFN_NANO_FORMAT);
    ifn_infer_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    size_t calls = heap->calls;
    plan.hdr.struct_size--;
    if (api->model_plan(*model, &source, &plan, &error) != IFN_INVALID_ARGUMENT)
        return 1;
    IFN_INFER_INIT(plan);
    if (api->model_plan(*model, &source, &plan, &error) || error.status ||
        plan.mapped_file_bytes != UINT64_C(63290582542) || plan.owned_device_bytes ||
        plan.peak_owned_device_bytes || plan.unknown_fields != IFN_INFER_MEMORY_UNKNOWN_HOST ||
        heap->calls != calls)
        return 1;
    if (!ifn_infer_lock(&(*model)->busy))
        return 1;
    int failed = api->model_info(*model, &info, &error) != IFN_BUSY ||
                 api->model_load(*model, &source, &error) != IFN_BUSY ||
                 api->model_close(model, &error) != IFN_BUSY;
    ifn_infer_unlock(&(*model)->busy);
    if (failed || !api->model_load(*model, &source, &error) || error.stage != IFN_STAGE_LOAD ||
        !error.status || heap->live != 1 || api->model_info(*model, &info, &error) ||
        info.state != IFN_HANDLE_FAILED || info.enabled_features || info.tokenizer_id.bytes ||
        api->model_load(*model, &source, &error) != IFN_INFER_INVALID_STATE)
        return 1;
    return 0;
}

int main(void) {
    const ifn_infer_api_v1 api = {.defaults = ifn_infer_defaults,
                                  .model_create = ifn_nano_model_create,
                                  .model_plan = ifn_nano_model_plan,
                                  .model_load = ifn_nano_model_load,
                                  .model_info = ifn_nano_model_info,
                                  .model_close = ifn_nano_model_close_v1};
    ifn_model_heap heap = {0};
    ifn_infer_model *model = NULL;
    int failed = ifn_model_checks(&api, &heap, &model);
    return api.model_close(&model, NULL) || model || heap.live || api.model_close(&model, NULL) ||
           failed;
}
