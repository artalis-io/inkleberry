/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include <ifn_infer_batch.h>
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef ifn_status(IFN_INFER_CALL *ifn_test_get_api)(uint32_t, uint32_t, const void **);

static ifn_infer_bytes ifn_test_text(const char *text) {
    return (ifn_infer_bytes){text, strlen(text)};
}

typedef struct {
    int32_t tokens[4];
    size_t count;
} ifn_test_tokens;

static uint32_t IFN_INFER_CALL ifn_test_emit(void *context, const ifn_infer_event_v1 *event) {
    ifn_test_tokens *received = context;
    assert(event->kind == IFN_EVENT_TOKENS && event->token_count == 1);
    assert(event->sequence == received->count &&
           event->generated_tokens_so_far == received->count + 1);
    assert(received->count < sizeof received->tokens / sizeof received->tokens[0]);
    received->tokens[received->count++] = event->tokens[0];
    return IFN_CALLBACK_CONTINUE;
}

static ifn_infer_request *ifn_test_request(const ifn_infer_api_v1 *api, ifn_infer_session *session,
                                           const int32_t *tokens, size_t count,
                                           const char *batch_profile) {
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = tokens;
    input.token_count = count;
    ifn_infer_request_config_v1 config;
    IFN_INFER_INIT(config);
    assert(!api->defaults(IFN_DEFAULT_REQUEST, &config, NULL));
    config.max_output_tokens = 2;
    ifn_infer_batch_request_v1 profile;
    IFN_INFER_INIT(profile);
    profile.execution_profile = ifn_test_text(batch_profile ? batch_profile : "");
    ifn_infer_extension_v1 extension;
    IFN_INFER_INIT(extension);
    extension.id = IFN_INFER_EXT_BATCH_REQUEST;
    extension.version = 1;
    extension.payload = &profile;
    extension.payload_bytes = sizeof profile;
    if (batch_profile)
        config.extensions = (ifn_infer_array){&extension, 1, sizeof extension, 0};
    ifn_infer_request *request;
    assert(!api->request_create(session, &input, &config, &request, NULL));
    return request;
}

static ifn_infer_batch *ifn_test_batch(const ifn_infer_batch_api_v1 *api, ifn_infer_session *s,
                                       ifn_infer_request *const requests[2],
                                       ifn_test_tokens captures[2], uint64_t limit) {
    ifn_infer_batch_config_v1 config;
    IFN_INFER_INIT(config);
    assert(!api->defaults(&config, NULL));
    config.max_additional_owned_host_bytes = limit;
    ifn_infer_batch_member_v1 members[2];
    for (size_t i = 0; i < 2; ++i) {
        IFN_INFER_INIT(members[i]);
        members[i].request = requests[i];
        members[i].emit = ifn_test_emit;
        members[i].context = &captures[i];
    }
    ifn_infer_array array = {members, 2, sizeof members[0], 0};
    ifn_infer_batch *batch;
    assert(!api->create(s, &config, array, &batch, NULL));
    return batch;
}

static void ifn_test_model(const ifn_infer_api_v1 *api, const ifn_infer_batch_api_v1 *batch_api,
                           ifn_infer_model *model, const char *path, const char *profile) {
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    source.directory = ifn_test_text(path);
    source.format_id = ifn_test_text("inkling-safetensors");
    assert(!api->model_load(model, &source, NULL));
    ifn_infer_session_config_v1 config;
    IFN_INFER_INIT(config);
    assert(!api->defaults(IFN_DEFAULT_SESSION, &config, NULL));
    config.context_tokens = 4;
    config.execution_profile = ifn_test_text(profile);
    ifn_infer_session *session;
    config.max_owned_host_bytes = 1;
    assert(api->session_create(model, &config, &session, NULL) == IFN_LIMIT && !session);
    config.max_owned_host_bytes = UINT64_MAX;
    assert(!api->session_create(model, &config, &session, NULL));
    assert(!api->session_prepare(session, NULL));
    ifn_infer_session_info_v1 session_info;
    IFN_INFER_INIT(session_info);
    assert(!api->session_info(session, &session_info, NULL));
    assert(session_info.resolved_execution_profile.bytes == strlen(profile) &&
           !memcmp(session_info.resolved_execution_profile.data, profile, strlen(profile)));
    assert(api->model_close(&model, NULL) == IFN_BUSY);
    ifn_infer_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    assert(!api->session_plan(session, &plan, NULL));
    assert(plan.owned_host_bytes && !plan.owned_device_bytes && !plan.unknown_fields);

    const int32_t tokens[] = {42, 127}, peer[] = {61};
    ifn_test_tokens solo[2] = {0}, batched[2] = {0};
    ifn_infer_request *requests[2];
    const int32_t reference[2][2] = {{28, 16}, {90, 30}};
    for (size_t i = 0; i < 2; ++i) {
        requests[i] = ifn_test_request(api, session, i ? peer : tokens, i ? 1 : 2, NULL);
        assert(!api->request_run(requests[i], ifn_test_emit, &solo[i], NULL));
        assert(solo[i].count == 2 &&
               memcmp(solo[i].tokens, reference[i], sizeof reference[i]) == 0);
        assert(!api->request_close(&requests[i], NULL));
        requests[i] = ifn_test_request(api, session, i ? peer : tokens, i ? 1 : 2, profile);
    }
    puts("CPU provider singleton: both prefill/decode sequences match pinned FP32 reference");
    fflush(stdout);

    ifn_infer_batch *batch = ifn_test_batch(batch_api, session, requests, batched, 4096);
    assert(batch_api->prepare(batch, NULL) == IFN_LIMIT);
    assert(api->request_close(&requests[0], NULL) == IFN_BUSY);
    assert(!batch_api->close(&batch, NULL));
    batch = ifn_test_batch(batch_api, session, requests, batched, UINT64_MAX);
    ifn_infer_batch_memory_plan_v1 batch_plan;
    IFN_INFER_INIT(batch_plan);
    assert(!batch_api->plan(batch, &batch_plan, NULL));
    assert(batch_plan.additional_owned_host_bytes && !batch_plan.combined_owned_device_bytes);
    assert(!batch_api->prepare(batch, NULL));
    assert(!batch_api->run(batch, NULL));
    for (size_t i = 0; i < 2; ++i) {
        assert(batched[i].count == solo[i].count);
        assert(memcmp(batched[i].tokens, solo[i].tokens, sizeof solo[i].tokens) == 0);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(!api->request_result(requests[i], &result, NULL));
        assert(!result.status && result.generated_tokens == 2 &&
               result.finish_reason == IFN_FINISH_OUTPUT_LIMIT_V1);
    }
    assert(!batch_api->close(&batch, NULL));
    for (size_t i = 0; i < 2; ++i)
        assert(!api->request_close(&requests[i], NULL));

    requests[0] = ifn_test_request(api, session, tokens, 2, profile);
    requests[1] = ifn_test_request(api, session, peer, 1, profile);
    uint32_t disposition;
    assert(!api->request_cancel(requests[0], &disposition, NULL) &&
           disposition == IFN_CANCEL_ACCEPTED);
    memset(batched, 0, sizeof batched);
    batch = ifn_test_batch(batch_api, session, requests, batched, UINT64_MAX);
    assert(!batch_api->prepare(batch, NULL));
    assert(!batch_api->run(batch, NULL));
    assert(!batched[0].count && batched[1].count == 2);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    assert(!api->request_result(requests[0], &result, NULL));
    assert(result.status == IFN_CANCELLED && result.finish_reason == IFN_FINISH_CANCELLED_V1);
    assert(!api->request_cancel(requests[0], &disposition, NULL) &&
           disposition == IFN_CANCEL_TOO_LATE);
    assert(!batch_api->close(&batch, NULL));
    for (size_t i = 0; i < 2; ++i)
        assert(!api->request_close(&requests[i], NULL));
    assert(!api->session_close(&session, NULL));
    puts("CPU provider B=2: equal tokens, independent cancellation, failed prepare and retirement");
}

int main(int argc, char **argv) {
    assert(argc >= 2 && argc <= 4);
#ifdef _WIN32
    HMODULE module = LoadLibraryA(argv[1]);
    assert(module);
    FARPROC symbol = GetProcAddress(module, "ifn_infer_get_api");
#else
    void *module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module)
        fprintf(stderr, "%s\n", dlerror());
    assert(module);
    void *symbol = dlsym(module, "ifn_infer_get_api");
#endif
    ifn_test_get_api discover;
    assert(symbol && sizeof discover == sizeof symbol);
    memcpy(&discover, &symbol, sizeof discover);
    const void *table = NULL;
    assert(discover(IFN_INFER_ABI_MAJOR + 1, 0, &table) == IFN_INFER_ABI_MISMATCH && !table);
    assert(!discover(IFN_INFER_ABI_MAJOR, IFN_INFER_ABI_MINOR, &table));
    const ifn_infer_api_v1 *api = table;
    ifn_infer_backend_info_v1 info;
    IFN_INFER_INIT(info);
    assert(!api->backend_info(&info, NULL));
    const char name[] = "artalis.inkleberry.cpu";
    assert(info.backend_id.bytes == sizeof name - 1 &&
           !memcmp(info.backend_id.data, name, sizeof name - 1));
    assert(info.compiled_features & IFN_INFER_CAP_RAW_TOKEN_IO);
    assert(api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &table, NULL) ==
           IFN_UNSUPPORTED);
    assert(!api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &table, NULL));
    const ifn_infer_batch_api_v1 *batch_api = table;
    ifn_infer_model_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    assert(!api->defaults(IFN_DEFAULT_MODEL, &cfg, NULL));
    ifn_infer_model *model;
    cfg.weight_profile = ifn_test_text("avx2");
    assert(api->model_create(&cfg, &model, NULL) == IFN_UNSUPPORTED && !model);
    assert(!api->defaults(IFN_DEFAULT_MODEL, &cfg, NULL));
    assert(!api->model_create(&cfg, &model, NULL));
    ifn_infer_session_config_v1 unsupported;
    IFN_INFER_INIT(unsupported);
    assert(!api->defaults(IFN_DEFAULT_SESSION, &unsupported, NULL));
    unsupported.execution_profile = ifn_test_text("cpu-invalid-fp32-v1");
    ifn_infer_session *invalid_session;
    assert(api->session_create(model, &unsupported, &invalid_session, NULL) == IFN_UNSUPPORTED &&
           !invalid_session);
    if (argc >= 3)
        ifn_test_model(api, batch_api, model, argv[2], argc == 4 ? argv[3] : "cpu-scalar-fp32-v1");
    assert(!api->model_close(&model, NULL));
#ifdef _WIN32
    assert(FreeLibrary(module));
#else
    assert(!dlclose(module));
#endif
    puts("CPU provider discovery and public ABI passed");
    return 0;
}
