/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Evaluation transport only. Installed public SDK; no tool or model mathematics. */
#include <ifn_core.h>
#include <ifn_infer.h>
#include <ifn_infer_inkling.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#define IFN_TOOL_CONTEXT 32768u
#define IFN_TOOL_OUTPUT 2048u
#define IFN_TOOL_CHECK(x)                                                                          \
    do {                                                                                           \
        status = (x);                                                                              \
        if (status != IFN_OK)                                                                      \
            goto done;                                                                             \
    } while (0)

typedef struct {
    int32_t ids[IFN_TOOL_OUTPUT];
    unsigned count;
    int cancel_after, invalid;
} ifn_tool_output;

static uint32_t ifn_tool_emit(void *context, const ifn_infer_event_v1 *event) {
    ifn_tool_output *o = context;
    if (event->kind != IFN_EVENT_TOKENS || !event->tokens || !event->token_count ||
        event->token_count > IFN_TOOL_OUTPUT - o->count) {
        o->invalid = 1;
        return IFN_CALLBACK_CANCEL;
    }
    for (uint64_t i = 0; i < event->token_count; i++) {
        int32_t token = event->tokens[i];
        if (token < 0 || token >= 200058) {
            o->invalid = 1;
            return IFN_CALLBACK_CANCEL;
        }
        o->ids[o->count++] = token;
    }
    return o->cancel_after > 0 && o->count >= (unsigned)o->cancel_after ? IFN_CALLBACK_CANCEL
                                                                        : IFN_CALLBACK_CONTINUE;
}

static void ifn_tool_ids(const int32_t *ids, size_t count) {
    putchar('[');
    for (size_t i = 0; i < count; i++)
        printf("%s%d", i ? "," : "", (int)ids[i]);
    putchar(']');
}

static int ifn_tool_read_ids(int32_t *ids, unsigned count) {
    for (unsigned i = 0; i < count; i++)
        if (scanf("%" SCNd32, ids + i) != 1 || ids[i] < 0 || ids[i] >= 200058)
            return 0;
    return getchar() == '\n';
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    ifn_status status = IFN_OK;
    const void *table = NULL;
    const ifn_infer_api_v1 *api = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    char path[2048], line[256], payload[131073], scope[65];
    int32_t ids[IFN_TOOL_CONTEXT];
    if (snprintf(path, sizeof path, "%s/tokenizer.json", argv[1]) >= (int)sizeof path)
        return 2;
    IFN_TOOL_CHECK(ifn_tokenizer_open(path, NULL, &tokenizer));
    IFN_TOOL_CHECK(ifn_tokenizer_scratch_create(NULL, &scratch));
    IFN_TOOL_CHECK(ifn_infer_get_api(1, 1, &table));
    api = table;
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_source_v1 source;
    ifn_infer_model_info_v1 mi;
    ifn_infer_session_info_v1 si;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(source);
    IFN_INFER_INIT(mi);
    IFN_INFER_INIT(si);
    IFN_TOOL_CHECK(api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    IFN_TOOL_CHECK(api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    mc.weight_profile = (ifn_infer_bytes){"nvfp4-mtp", 9};
    mc.required_features = IFN_INFER_CAP_RAW_TOKEN_IO;
    sc.context_tokens = IFN_TOOL_CONTEXT;
    sc.execution_profile = (ifn_infer_bytes){"fp8-graph", 9};
    source.directory = (ifn_infer_bytes){argv[1], strlen(argv[1])};
    source.format_id = (ifn_infer_bytes){"inkling-safetensors", 19};
    IFN_TOOL_CHECK(api->model_create(&mc, &model, NULL));
    IFN_TOOL_CHECK(api->model_load(model, &source, NULL));
    IFN_TOOL_CHECK(api->session_create(model, &sc, &session, NULL));
    IFN_TOOL_CHECK(api->session_prepare(session, NULL));
    IFN_TOOL_CHECK(api->model_info(model, &mi, NULL));
    IFN_TOOL_CHECK(api->session_info(session, &si, NULL));
    if (mi.resolved_weight_profile.bytes != 9 ||
        memcmp(mi.resolved_weight_profile.data, "nvfp4-mtp", 9) ||
        si.resolved_execution_profile.bytes != 9 ||
        memcmp(si.resolved_execution_profile.data, "fp8-graph", 9) ||
        si.context_tokens != IFN_TOOL_CONTEXT) {
        status = IFN_UNSUPPORTED;
        goto done;
    }
    puts("{\"ready\":true,\"weight_profile\":\"nvfp4-mtp\",\"execution_profile\":\"fp8-graph\"}");
    fflush(stdout);
    unsigned operations = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (++operations > 20000 || !strchr(line, '\n')) {
            status = IFN_LIMIT;
            goto done;
        }
        if (!strcmp(line, "Q\n"))
            break;
        unsigned count, special, scope_bytes;
        int cancel_after;
        char extra;
        if (sscanf(line, "E %u %u %c", &special, &count, &extra) == 2) {
            if (special > 1 || count > 131072 || fread(payload, 1, count, stdin) != count ||
                getchar() != '\n') {
                status = IFN_INVALID_ARGUMENT;
                goto done;
            }
            size_t needed = 0;
            IFN_TOOL_CHECK(ifn_tokenizer_encode(tokenizer, payload, count, special, scratch, ids,
                                                IFN_TOOL_CONTEXT, &needed));
            fputs("{\"ids\":", stdout);
            ifn_tool_ids(ids, needed);
            puts("}");
        } else if (sscanf(line, "D %u %c", &count, &extra) == 1) {
            if (!count || count > IFN_TOOL_CONTEXT || !ifn_tool_read_ids(ids, count)) {
                status = IFN_INVALID_ARGUMENT;
                goto done;
            }
            fputs("{\"hex\":\"", stdout);
            for (unsigned i = 0; i < count; i++) {
                const void *bytes = NULL;
                size_t length = 0;
                IFN_TOOL_CHECK(ifn_tokenizer_decode(tokenizer, ids[i], 0, &bytes, &length));
                if (length > 1024) {
                    status = IFN_LIMIT;
                    goto done;
                }
                for (size_t j = 0; j < length; j++)
                    printf("%02x", ((const unsigned char *)bytes)[j]);
            }
            puts("\"}");
        } else if (sscanf(line, "G %u %d %u %c", &count, &cancel_after, &scope_bytes, &extra) ==
                   3) {
            if (!count || count > IFN_TOOL_CONTEXT - IFN_TOOL_OUTPUT || cancel_after < -1 ||
                cancel_after > (int)IFN_TOOL_OUTPUT || scope_bytes > 64 ||
                !ifn_tool_read_ids(ids, count) ||
                fread(scope, 1, scope_bytes, stdin) != scope_bytes || getchar() != '\n') {
                status = IFN_INVALID_ARGUMENT;
                goto done;
            }
            ifn_infer_request_config_v1 rc;
            ifn_infer_input_v1 input;
            ifn_infer_result_v1 result;
            ifn_infer_inkling_request_v1 tuning;
            ifn_infer_extension_v1 ext;
            IFN_INFER_INIT(rc);
            IFN_INFER_INIT(input);
            IFN_INFER_INIT(result);
            IFN_INFER_INIT(tuning);
            IFN_INFER_INIT(ext);
            IFN_TOOL_CHECK(api->defaults(IFN_DEFAULT_REQUEST, &rc, NULL));
            rc.max_output_tokens = IFN_TOOL_OUTPUT;
            rc.temperature = 0;
            rc.top_p = 0.95f;
            rc.top_k = 0;
            rc.seed = 42;
            rc.output_kind = IFN_OUTPUT_RAW_TOKENS;
            rc.cache_scope = (ifn_infer_bytes){scope_bytes ? scope : NULL, scope_bytes};
            tuning.draft_tokens = 7;
            tuning.adaptive = 1;
            tuning.prompt_lookup = 1;
            tuning.spec_threshold = 0.8f;
            ext.id = IFN_INFER_EXT_INKLING_REQUEST;
            ext.version = 1;
            ext.payload = &tuning;
            ext.payload_bytes = sizeof tuning;
            rc.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
            input.kind = IFN_INPUT_TOKENS;
            input.tokens = ids;
            input.token_count = count;
            ifn_infer_request *request = NULL;
            IFN_TOOL_CHECK(api->request_create(session, &input, &rc, &request, NULL));
            ifn_tool_output output = {0};
            output.cancel_after = cancel_after;
            if (cancel_after == -1) {
                uint32_t disposition = 0;
                status = api->request_cancel(request, &disposition, NULL);
            }
            ifn_status run_status = status;
            if (status == IFN_OK)
                run_status = api->request_run(request, ifn_tool_emit, &output, NULL);
            status = api->request_result(request, &result, NULL);
            ifn_status closed = api->request_close(&request, NULL);
            if (status != IFN_OK || closed != IFN_OK || output.invalid) {
                status = IFN_IO;
                goto done;
            }
            printf("{\"status\":%u,\"run_status\":%u,\"finish\":%u,\"reused_tokens\":%" PRIu64
                   ",\"generated_tokens\":%" PRIu64 ",\"tokens\":",
                   result.status, run_status, result.finish_reason, result.prefix_reused_tokens,
                   result.generated_tokens);
            ifn_tool_ids(output.ids, output.count);
            puts("}");
            if (run_status != IFN_OK && run_status != IFN_CANCELLED) {
                status = run_status;
                goto done;
            }
        } else {
            status = IFN_INVALID_ARGUMENT;
            goto done;
        }
        fflush(stdout);
    }
    if (ferror(stdin))
        status = IFN_IO;
done:
    if (api) {
        if (api->session_close(&session, NULL) != IFN_OK)
            status = IFN_IO;
        if (api->model_close(&model, NULL) != IFN_OK)
            status = IFN_IO;
    }
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(tokenizer);
    printf("{\"closed\":%s,\"status\":%u}\n", status == IFN_OK ? "true" : "false", status);
    return status != IFN_OK || ferror(stdout);
}
