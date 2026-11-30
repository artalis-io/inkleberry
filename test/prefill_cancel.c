/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Installed public-ABI qualification. No private engine or transport headers. */
#define _POSIX_C_SOURCE 200809L
#include <ifn_infer.h>
#include <ifn_infer_inkling.h>
#include "platform.h"
#include <inttypes.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define IFN_PREFILL_REQUIRE(x)                                                                     \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "prefill-cancel:%d: %s\n", __LINE__, #x);                              \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)

typedef struct {
    int32_t tokens[64];
    size_t count;
} ifn_prefill_output;

typedef struct {
    const ifn_infer_api_v1 *api;
    ifn_infer_request *request;
    ifn_prefill_output output;
    atomic_bool finished;
    ifn_status status;
} ifn_prefill_task;

static uint64_t ifn_prefill_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static uint32_t ifn_prefill_collect(void *context, const ifn_infer_event_v1 *event) {
    ifn_prefill_output *o = context;
    if (event->kind != IFN_EVENT_TOKENS || !event->tokens || !event->token_count ||
        event->token_count > 64 - o->count)
        return IFN_CALLBACK_CANCEL;
    memcpy(o->tokens + o->count, event->tokens, (size_t)event->token_count * sizeof(int32_t));
    o->count += (size_t)event->token_count;
    return IFN_CALLBACK_CONTINUE;
}

static void *ifn_prefill_run(void *context) {
    ifn_prefill_task *t = context;
    t->status = t->api->request_run(t->request, ifn_prefill_collect, &t->output, NULL);
    atomic_store(&t->finished, true);
    return NULL;
}

static int ifn_prefill_interrupt(const ifn_infer_api_v1 *api, ifn_infer_request *request,
                                 unsigned profile, unsigned repetition) {
    ifn_prefill_task task = {.api = api, .request = request};
    atomic_init(&task.finished, false);
    ifn_test_thread thread;
    if (ifn_test_thread_create(&thread, NULL, ifn_prefill_run, &task))
        return 0;
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    uint64_t observed = 0, started = ifn_prefill_now(), cancelled_at = 0;
    uint32_t disposition = 0;
    int read_failed = 0;
    while (!atomic_load(&task.finished) && ifn_prefill_now() - started < UINT64_C(20000000000)) {
        if (api->request_progress(request, &progress, NULL)) {
            read_failed = 1;
            break;
        }
        if (progress.state == IFN_REQUEST_RUNNING && progress.prompt_tokens_processed >= 2048 &&
            !progress.generated_tokens) {
            observed = progress.prompt_tokens_processed;
            cancelled_at = ifn_prefill_now();
            break;
        }
        const struct timespec pause = {0, 1000000};
        nanosleep(&pause, NULL);
    }
    /* Always join the owned worker before reading callback storage or closing. */
    ifn_status cancel_status = api->request_cancel(request, &disposition, NULL);
    if (ifn_test_thread_join(thread, NULL))
        return 0;
    uint64_t ended = ifn_prefill_now();
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    int valid = !read_failed && observed && cancelled_at && cancel_status == IFN_OK &&
                disposition == IFN_CANCEL_ACCEPTED && task.status == IFN_CANCELLED &&
                api->request_progress(request, &progress, NULL) == IFN_OK &&
                api->request_result(request, &result, NULL) == IFN_OK &&
                result.status == IFN_CANCELLED && result.finish_reason == IFN_FINISH_CANCELLED_V1 &&
                !task.output.count && !result.generated_tokens && !result.prefix_reused_tokens &&
                progress.prompt_tokens_processed >= observed &&
                progress.prompt_tokens_processed < result.input_tokens && ended >= cancelled_at &&
                ended - cancelled_at < UINT64_C(5000000000);
    printf("{\"kind\":\"prefill\",\"profile\":%u,\"repetition\":%u,\"passed\":%s,"
           "\"observed\":%" PRIu64 ",\"processed\":%" PRIu64 ",\"input_tokens\":%" PRIu64
           ",\"generated\":%zu,\"cancel_ns\":%" PRIu64 "}\n",
           profile, repetition, valid ? "true" : "false", observed,
           progress.prompt_tokens_processed, result.input_tokens, task.output.count,
           cancelled_at && ended >= cancelled_at ? ended - cancelled_at : 0);
    fflush(stdout);
    return valid;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    int failed = 0;
    const void *table = NULL;
    const ifn_infer_api_v1 *api = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_request *request = NULL;
    char *large = NULL;
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_request_config_v1 rc;
    ifn_infer_source_v1 source;
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(rc);
    IFN_INFER_INIT(source);
    IFN_INFER_INIT(input);
    IFN_PREFILL_REQUIRE(ifn_infer_get_api(1, 0, &table) == IFN_OK);
    api = table;
    IFN_PREFILL_REQUIRE(api->defaults(IFN_DEFAULT_MODEL, &mc, NULL) == IFN_OK);
    IFN_PREFILL_REQUIRE(api->defaults(IFN_DEFAULT_SESSION, &sc, NULL) == IFN_OK);
    IFN_PREFILL_REQUIRE(api->defaults(IFN_DEFAULT_REQUEST, &rc, NULL) == IFN_OK);
    mc.weight_profile = (ifn_infer_bytes){"nvfp4-mtp", 9};
    source.directory = (ifn_infer_bytes){argv[1], strlen(argv[1])};
    source.format_id = (ifn_infer_bytes){"inkling-safetensors", 19};
    sc.context_tokens = 65536;
    rc.max_output_tokens = 64;
    rc.max_event_bytes = sizeof(int32_t);
    rc.output_kind = IFN_OUTPUT_RAW_TOKENS;
    IFN_PREFILL_REQUIRE(api->model_create(&mc, &model, NULL) == IFN_OK);
    IFN_PREFILL_REQUIRE(api->model_load(model, &source, NULL) == IFN_OK);
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    IFN_PREFILL_REQUIRE(api->model_info(model, &info, NULL) == IFN_OK &&
                        (info.enabled_features & IFN_INFER_CAP_PREFILL_PROGRESS));
    IFN_PREFILL_REQUIRE(api->session_create(model, &sc, &session, NULL) == IFN_OK);
    IFN_PREFILL_REQUIRE(api->session_prepare(session, NULL) == IFN_OK);
    large = malloc(6 * 32768 + 64);
    IFN_PREFILL_REQUIRE(large);
    for (size_t i = 0; i < 32768; i++)
        memcpy(large + i * 6, "alpha ", 6);
    strcpy(large + 6 * 32768, "\nReply only OK.");
    ifn_infer_message_v1 message;
    IFN_INFER_INIT(message);
    message.role = IFN_ROLE_USER;
    message.content_present = 1;
    input.kind = IFN_INPUT_CHAT;
    input.messages = (ifn_infer_array){&message, 1, sizeof message, 0};
    for (unsigned profile = 0; profile < 3; profile++) {
        ifn_infer_inkling_request_v1 tuning;
        ifn_infer_extension_v1 extension;
        IFN_INFER_INIT(tuning);
        IFN_INFER_INIT(extension);
        tuning.draft_tokens = profile == 2 ? 7 : profile == 1 ? 4 : 0;
        tuning.adaptive = tuning.prompt_lookup = profile == 2;
        tuning.spec_threshold = .8f;
        extension.id = IFN_INFER_EXT_INKLING_REQUEST;
        extension.version = 1;
        extension.payload = &tuning;
        extension.payload_bytes = sizeof tuning;
        rc.extensions = (ifn_infer_array){&extension, 1, sizeof extension, 0};
        const char *probe = "What is 2 + 2? Reply only with the number.";
        message.content = (ifn_infer_bytes){probe, strlen(probe)};
        IFN_PREFILL_REQUIRE(api->request_create(session, &input, &rc, &request, NULL) == IFN_OK);
        ifn_prefill_output baseline = {0};
        IFN_PREFILL_REQUIRE(api->request_run(request, ifn_prefill_collect, &baseline, NULL) ==
                                IFN_OK &&
                            baseline.count);
        printf("{\"kind\":\"baseline\",\"profile\":%u,\"output\":[", profile);
        for (size_t i = 0; i < baseline.count; i++)
            printf("%s%d", i ? "," : "", baseline.tokens[i]);
        puts("]}");
        IFN_PREFILL_REQUIRE(api->request_close(&request, NULL) == IFN_OK);
        for (unsigned repetition = 0; repetition < 3; repetition++) {
            message.content = (ifn_infer_bytes){large, strlen(large)};
            IFN_PREFILL_REQUIRE(api->request_create(session, &input, &rc, &request, NULL) ==
                                IFN_OK);
            IFN_PREFILL_REQUIRE(ifn_prefill_interrupt(api, request, profile, repetition));
            IFN_PREFILL_REQUIRE(api->request_close(&request, NULL) == IFN_OK);
            message.content = (ifn_infer_bytes){probe, strlen(probe)};
            IFN_PREFILL_REQUIRE(api->request_create(session, &input, &rc, &request, NULL) ==
                                IFN_OK);
            ifn_prefill_output recovered = {0};
            IFN_PREFILL_REQUIRE(
                api->request_run(request, ifn_prefill_collect, &recovered, NULL) == IFN_OK &&
                recovered.count == baseline.count &&
                !memcmp(recovered.tokens, baseline.tokens, baseline.count * sizeof(int32_t)));
            IFN_PREFILL_REQUIRE(api->request_close(&request, NULL) == IFN_OK);
            printf("{\"kind\":\"recovery\",\"profile\":%u,\"repetition\":%u,\"passed\":true,"
                   "\"output\":[",
                   profile, repetition);
            for (size_t i = 0; i < recovered.count; i++)
                printf("%s%d", i ? "," : "", recovered.tokens[i]);
            puts("]}");
            fflush(stdout);
        }
    }
done:
    free(large);
    if (api) {
        if (api->request_close(&request, NULL) || api->session_close(&session, NULL) ||
            api->model_close(&model, NULL))
            failed = 1;
    }
    printf("{\"kind\":\"end\",\"passed\":%s}\n", failed ? "false" : "true");
    return failed;
}
