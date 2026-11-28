/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Optional external assessment client. Installed public ABI only. */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#endif
#include <ifn_infer.h>
#include <ifn_infer_inkling.h>
#include "profile.h"
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

#define IFN_EVAL_TEXT_CAP 65536
#define IFN_EVAL_PROMPT_CAP 131072
#define IFN_EVAL_CHECK(call)                                                                       \
    do {                                                                                           \
        status = (call);                                                                           \
        if (status != IFN_OK)                                                                      \
            goto done;                                                                             \
    } while (0)

typedef struct {
    char content[IFN_EVAL_TEXT_CAP], reasoning[IFN_EVAL_TEXT_CAP];
    size_t content_bytes, reasoning_bytes;
    uint64_t first_ns;
    int overflow;
} ifn_eval_output;

static uint64_t ifn_eval_now(void) {
    struct timespec t;
    return clock_gettime(CLOCK_MONOTONIC, &t)
               ? 0
               : (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static void ifn_eval_json(const void *data, size_t bytes) {
    const unsigned char *p = data;
    putchar('"');
    for (size_t i = 0; i < bytes; i++) {
        if (p[i] == '"' || p[i] == '\\') {
            putchar('\\');
            putchar(p[i]);
        } else if (p[i] < 32)
            printf("\\u%04x", p[i]);
        else
            putchar(p[i]);
    }
    putchar('"');
}

static int ifn_eval_equal(ifn_infer_bytes span, const char *text) {
    return span.bytes == strlen(text) && span.data && !memcmp(span.data, text, strlen(text));
}

static uint32_t ifn_eval_emit(void *context, const ifn_infer_event_v1 *event) {
    ifn_eval_output *o = context;
    if (!o->first_ns)
        o->first_ns = ifn_eval_now();
    char *destination;
    size_t *used;
    if (event->kind == IFN_EVENT_CONTENT) {
        destination = o->content;
        used = &o->content_bytes;
    } else if (event->kind == IFN_EVENT_REASONING) {
        destination = o->reasoning;
        used = &o->reasoning_bytes;
    } else {
        o->overflow = 1;
        return IFN_CALLBACK_CANCEL;
    }
    if (event->text.bytes > IFN_EVAL_TEXT_CAP - *used) {
        o->overflow = 1;
        return IFN_CALLBACK_CANCEL;
    }
    memcpy(destination + *used, event->text.data, (size_t)event->text.bytes);
    *used += (size_t)event->text.bytes;
    return IFN_CALLBACK_CONTINUE;
}

static ifn_status ifn_eval_one(const ifn_infer_api_v1 *api, ifn_infer_session *session,
                               const char *id, const char *prompt, size_t bytes,
                               ifn_eval_output *o) {
    memset(o, 0, sizeof *o);
    ifn_infer_request_config_v1 rc;
    ifn_infer_input_v1 input;
    ifn_infer_message_v1 message;
    ifn_infer_inkling_request_v1 tuning;
    ifn_infer_extension_v1 ext;
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(rc);
    IFN_INFER_INIT(input);
    IFN_INFER_INIT(message);
    IFN_INFER_INIT(tuning);
    IFN_INFER_INIT(ext);
    IFN_INFER_INIT(result);
    ifn_status status = api->defaults(IFN_DEFAULT_REQUEST, &rc, NULL);
    if (status != IFN_OK)
        return status;
    rc.max_output_tokens = IFN_EVAL_MAX_OUTPUT_TOKENS;
    rc.temperature = IFN_EVAL_TEMPERATURE;
    rc.top_p = IFN_EVAL_TOP_P;
    rc.top_k = IFN_EVAL_TOP_K;
    rc.seed = IFN_EVAL_SEED;
    rc.output_kind = IFN_OUTPUT_TEXT;
    rc.output_flags = IFN_INFER_OUTPUT_REASONING;
    rc.cache_scope = (ifn_infer_bytes){NULL, 0};
    tuning.draft_tokens = IFN_EVAL_DRAFT_TOKENS;
    tuning.adaptive = IFN_EVAL_ADAPTIVE;
    tuning.prompt_lookup = IFN_EVAL_PROMPT_LOOKUP;
    tuning.spec_threshold = IFN_EVAL_SPEC_THRESHOLD;
    tuning.enable_thinking = IFN_EVAL_ENABLE_THINKING;
    tuning.thinking_effort = IFN_EVAL_THINKING_EFFORT;
    ext.id = IFN_INFER_EXT_INKLING_REQUEST;
    ext.version = 1;
    ext.payload = &tuning;
    ext.payload_bytes = sizeof tuning;
    rc.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    message.role = IFN_ROLE_USER;
    message.content_present = 1;
    message.content = (ifn_infer_bytes){prompt, bytes};
    input.kind = IFN_INPUT_CHAT;
    input.messages = (ifn_infer_array){&message, 1, sizeof message, 0};
    ifn_infer_request *request = NULL;
    uint64_t started = ifn_eval_now();
    status = api->session_clear_cache(session, NULL);
    if (status == IFN_OK)
        status = api->request_create(session, &input, &rc, &request, NULL);
    if (status == IFN_OK)
        status = api->request_run(request, ifn_eval_emit, o, NULL);
    if (request) {
        ifn_status fetched = api->request_result(request, &result, NULL);
        if (fetched != IFN_OK && status == IFN_OK)
            status = fetched;
        if (fetched == IFN_OK && status == IFN_OK && result.status != IFN_OK)
            status = result.status;
    }
    struct rusage usage;
    uint64_t rss = 0;
    if (!getrusage(RUSAGE_SELF, &usage)) {
#ifdef __APPLE__
        rss = (uint64_t)usage.ru_maxrss;
#else
        rss = (uint64_t)usage.ru_maxrss * 1024;
#endif
    }
    printf("{\"kind\":\"result\",\"id\":");
    ifn_eval_json(id, strlen(id));
    printf(",\"status\":%d,\"finish\":%u,\"input_tokens\":%" PRIu64 ",\"generated_tokens\":%" PRIu64
           ",\"reused_tokens\":%" PRIu64 ",\"utf8_replacements\":%" PRIu64
           ",\"overflow\":%s,\"run_ns\":%" PRIu64 ",\"ttft_ns\":%" PRIu64
           ",\"rss_peak_bytes\":%" PRIu64 ",\"content\":",
           (int)status, result.finish_reason, result.input_tokens, result.generated_tokens,
           result.prefix_reused_tokens, result.utf8_replacements, o->overflow ? "true" : "false",
           result.run_ns, o->first_ns >= started ? o->first_ns - started : 0, rss);
    ifn_eval_json(o->content, o->content_bytes);
    printf(",\"reasoning\":");
    ifn_eval_json(o->reasoning, o->reasoning_bytes);
    puts("}");
    fflush(stdout);
    ifn_status closed = api->request_close(&request, NULL);
    if (status == IFN_OK)
        status = closed;
    if (o->overflow && status == IFN_OK)
        status = IFN_IO;
    return status;
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    ifn_status status = IFN_OK;
    const void *table = NULL;
    const ifn_infer_api_v1 *api = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    FILE *jobs = NULL;
    char *prompt = malloc(IFN_EVAL_PROMPT_CAP);
    ifn_eval_output *out = malloc(sizeof *out);
    unsigned count = 0;
    if (!prompt || !out) {
        status = IFN_OUT_OF_MEMORY;
        goto done;
    }
    IFN_EVAL_CHECK(ifn_infer_get_api(1, 1, &table));
    api = table;
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_source_v1 source;
    ifn_infer_model_info_v1 mi;
    ifn_infer_session_info_v1 si;
    ifn_infer_backend_info_v1 bi;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(source);
    IFN_INFER_INIT(mi);
    IFN_INFER_INIT(si);
    IFN_INFER_INIT(bi);
    IFN_EVAL_CHECK(api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    IFN_EVAL_CHECK(api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    mc.weight_profile =
        (ifn_infer_bytes){IFN_EVAL_WEIGHT_PROFILE, sizeof(IFN_EVAL_WEIGHT_PROFILE) - 1};
    sc.execution_profile =
        (ifn_infer_bytes){IFN_EVAL_EXECUTION_PROFILE, sizeof(IFN_EVAL_EXECUTION_PROFILE) - 1};
    sc.context_tokens = IFN_EVAL_CONTEXT_TOKENS;
    source.directory = (ifn_infer_bytes){argv[1], strlen(argv[1])};
    source.format_id = (ifn_infer_bytes){"inkling-safetensors", 19};
    IFN_EVAL_CHECK(api->model_create(&mc, &model, NULL));
    IFN_EVAL_CHECK(api->model_load(model, &source, NULL));
    IFN_EVAL_CHECK(api->session_create(model, &sc, &session, NULL));
    IFN_EVAL_CHECK(api->session_prepare(session, NULL));
    IFN_EVAL_CHECK(api->model_info(model, &mi, NULL));
    IFN_EVAL_CHECK(api->session_info(session, &si, NULL));
    IFN_EVAL_CHECK(api->backend_info(&bi, NULL));
    if (!ifn_eval_equal(mi.resolved_weight_profile, IFN_EVAL_WEIGHT_PROFILE) ||
        !ifn_eval_equal(si.resolved_execution_profile, IFN_EVAL_EXECUTION_PROFILE) ||
        si.context_tokens != IFN_EVAL_CONTEXT_TOKENS) {
        status = IFN_INVALID_ARGUMENT;
        goto done;
    }
    printf("{\"kind\":\"header\",\"version\":1,\"profile_sha256\":\"%s\",\"backend\":",
           IFN_EVAL_PROFILE_SHA);
    ifn_eval_json(bi.backend_id.data, (size_t)bi.backend_id.bytes);
    printf(",\"engine_revision\":");
    ifn_eval_json(bi.engine_revision.data, (size_t)bi.engine_revision.bytes);
    puts("}");
    fflush(stdout);
    IFN_EVAL_CHECK(ifn_eval_one(api, session, "_warmup", "Return only READY.", 18, out));
    jobs = fopen(argv[2], "rb");
    if (!jobs) {
        status = IFN_IO;
        goto done;
    }
    char id[96], line[64];
    while (fgets(id, sizeof id, jobs)) {
        size_t n = strlen(id);
        if (n < 2 || id[n - 1] != '\n' || ++count > 1000) {
            status = IFN_INVALID_ARGUMENT;
            goto done;
        }
        id[--n] = 0;
        for (size_t i = 0; i < n; i++)
            if (!isalnum((unsigned char)id[i]) && id[i] != '-' && id[i] != '_') {
                status = IFN_INVALID_ARGUMENT;
                goto done;
            }
        if (!strcmp(id, "_warmup") || !fgets(line, sizeof line, jobs)) {
            status = IFN_INVALID_ARGUMENT;
            goto done;
        }
        errno = 0;
        char *end;
        unsigned long long bytes = strtoull(line, &end, 10);
        if (errno || !bytes || bytes > IFN_EVAL_PROMPT_CAP || end == line || strcmp(end, "\n") ||
            line[0] < '0' || line[0] > '9') {
            status = IFN_INVALID_ARGUMENT;
            goto done;
        }
        if (fread(prompt, 1, (size_t)bytes, jobs) != bytes || fgetc(jobs) != '\n' ||
            memchr(prompt, 0, (size_t)bytes)) {
            status = IFN_IO;
            goto done;
        }
        IFN_EVAL_CHECK(ifn_eval_one(api, session, id, prompt, (size_t)bytes, out));
    }
    if (ferror(jobs) || !count)
        status = IFN_IO;
done:
    if (jobs && fclose(jobs))
        status = IFN_IO;
    if (api) {
        if (api->session_close(&session, NULL) != IFN_OK)
            status = IFN_IO;
        if (api->model_close(&model, NULL) != IFN_OK)
            status = IFN_IO;
    }
    free(prompt);
    free(out);
    printf("{\"kind\":\"end\",\"execution_ok\":%s,\"cases\":%u,\"status\":%d}\n",
           status == IFN_OK ? "true" : "false", count, (int)status);
    return status != IFN_OK || ferror(stdout);
}
