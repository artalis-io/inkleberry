/* SPDX-License-Identifier: Apache-2.0 */
/* Black-box installed consumer. Only use the v1 table and plain token IDs. */
#define _POSIX_C_SOURCE 200809L
#include <ifn_infer.h>
#include <stdbool.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define IFN_CHECK(expr)                                                                            \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            fprintf(stderr, "%d: %s\n", __LINE__, #expr);                                          \
            abort();                                                                               \
        }                                                                                          \
    } while (0)
static const ifn_infer_api_v1 *api;
static ifn_infer_session *session;
static ifn_infer_request *current;
static int32_t prompt[8192], expected[512], probe[4];
static uint64_t events;
static int mode;
static double first, last, cancel_at;
static char text[8192];
static size_t used;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
static int handoff;

static double ifn_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static uint32_t ifn_collect(void *ctx, const ifn_infer_event_v1 *event) {
    (void)ctx;
    last = ifn_now();
    if (!events)
        first = last;
    IFN_CHECK(event->sequence == events);
    ++events;
    if (event->kind == IFN_EVENT_TOKENS) {
        IFN_CHECK(event->token_count == 1 && event->generated_tokens_so_far == events);
        if (mode == 1)
            IFN_CHECK(events <= 512 && event->tokens[0] == expected[events - 1]);
        if (mode == 2 || mode == 3)
            IFN_CHECK(events <= 4);
        if (mode == 2)
            probe[events - 1] = event->tokens[0];
        if (mode == 3)
            IFN_CHECK(probe[events - 1] == event->tokens[0]);
    } else {
        IFN_CHECK(event->text.bytes <= 4 && used + event->text.bytes < sizeof text);
        memcpy(text + used, event->text.data, event->text.bytes);
        used += event->text.bytes;
        text[used] = 0;
    }
    if (events == 1) {
        ifn_infer_result_v1 res;
        IFN_INFER_INIT(res);
        IFN_CHECK(api->request_result(current, &res, NULL) == IFN_INFER_NOT_READY);
        IFN_CHECK(api->request_close(&current, NULL) == IFN_BUSY);
        IFN_CHECK(api->session_close(&session, NULL) == IFN_BUSY);
        IFN_CHECK(api->request_run(current, ifn_collect, NULL, NULL) == IFN_BUSY);
        if (mode == 4)
            return IFN_CALLBACK_STOP;
        if (mode == 5)
            return IFN_CALLBACK_CANCEL;
        if (mode == 6)
            return 999;
    }
    if (mode == 9 && events == 2) {
        pthread_mutex_lock(&gate);
        handoff = 1;
        pthread_cond_signal(&ready);
        while (handoff != 2)
            pthread_cond_wait(&ready, &gate);
        pthread_mutex_unlock(&gate);
        struct timespec slow = {0, 20000000};
        nanosleep(&slow, NULL);
    }
    if (mode == 7 && events == 4)
        return IFN_CALLBACK_CANCEL;
    return IFN_CALLBACK_CONTINUE;
}

static void *ifn_interrupt(void *arg) {
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    do {
        IFN_CHECK(!api->request_progress(current, &progress, NULL));
        IFN_CHECK(progress.state <= IFN_REQUEST_RUNNING);
    } while (progress.state != IFN_REQUEST_RUNNING);
    long ms = *(long *)arg;
    struct timespec delay = {ms / 1000, (ms % 1000) * 1000000};
    if (mode == 9) {
        pthread_mutex_lock(&gate);
        while (handoff != 1)
            pthread_cond_wait(&ready, &gate);
        IFN_CHECK(!api->request_progress(current, &progress, NULL));
        IFN_CHECK(progress.prompt_tokens_processed == 32 && progress.generated_tokens == 2);
    } else
        nanosleep(&delay, NULL);
    uint32_t reply;
    cancel_at = ifn_now();
    IFN_CHECK(!api->request_cancel(current, &reply, NULL) && reply == IFN_CANCEL_ACCEPTED);
    if (mode == 9) {
        handoff = 2;
        pthread_cond_signal(&ready);
        pthread_mutex_unlock(&gate);
    }
    return NULL;
}

static ifn_infer_result_v1 ifn_execute(const ifn_infer_input_v1 *in,
                                       ifn_infer_request_config_v1 *cfg, int action, long ms) {
    mode = action;
    events = used = 0;
    first = last = cancel_at = 0;
    text[0] = 0;
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    IFN_CHECK(!api->request_create(session, in, cfg, &current, &error));
    uint32_t reply;
    if (ms < 0) {
        IFN_CHECK(!api->request_cancel(current, &reply, NULL) && reply == IFN_CANCEL_ACCEPTED);
        IFN_CHECK(!api->request_cancel(current, &reply, NULL) &&
                  reply == IFN_CANCEL_ALREADY_REQUESTED);
    }
    pthread_t thread;
    if (ms > 0)
        IFN_CHECK(!pthread_create(&thread, NULL, ifn_interrupt, &ms));
    double start = ifn_now();
    ifn_status st = api->request_run(current, ifn_collect, NULL, &error);
    double end = ifn_now();
    if (ms > 0)
        IFN_CHECK(!pthread_join(thread, NULL));
    ifn_infer_result_v1 res;
    IFN_INFER_INIT(res);
    IFN_CHECK(!api->request_result(current, &res, NULL));
    printf("mode=%d delay_ms=%ld status=%d reason=%u input=%llu generated=%llu events=%llu "
           "ttft=%.6f wall=%.6f decode=%.3f cancel_drain_ms=%.3f\n",
           action, ms, (int)st, res.finish_reason, (unsigned long long)res.input_tokens,
           (unsigned long long)res.generated_tokens, (unsigned long long)events,
           first ? first - start : 0, end - start,
           cfg->output_kind == IFN_OUTPUT_RAW_TOKENS && last > first ? (events - 1) / (last - first)
                                                                     : 0,
           cancel_at ? (end - cancel_at) * 1000 : 0);
    IFN_CHECK(st == res.status);
    IFN_CHECK(st == (ms || action == 5 || action == 7 ? IFN_CANCELLED
                     : action == 6                    ? IFN_INVALID_ARGUMENT
                                                      : IFN_OK));
    if (action == 9)
        IFN_CHECK(events == 2 && res.generated_tokens == 2 && last <= cancel_at);
    else if (ms)
        IFN_CHECK(!events && !res.generated_tokens);
    if (st == IFN_CANCELLED)
        IFN_CHECK(res.cancel_requested && res.finish_reason == IFN_FINISH_CANCELLED_V1);
    if (action == 4)
        IFN_CHECK(events == 1 && res.finish_reason == IFN_FINISH_CALLBACK_V1);
    if (action == 5 || action == 6)
        IFN_CHECK(events == 1);
    if (action == 7)
        IFN_CHECK(events == 4);
    if (action == 1 || action == 2 || action == 3)
        IFN_CHECK(events == cfg->max_output_tokens);
    IFN_CHECK(!api->request_cancel(current, &reply, NULL) && reply == IFN_CANCEL_TOO_LATE);
    IFN_CHECK(api->request_run(current, ifn_collect, NULL, NULL) == IFN_INFER_INVALID_STATE);
    IFN_CHECK(!api->request_close(&current, NULL));
    return res;
}

static void ifn_raw(int n, int count, int action, long ms) {
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = prompt;
    in.token_count = n;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL));
    cfg.output_kind = action == 8 ? IFN_OUTPUT_DISCARD : IFN_OUTPUT_RAW_TOKENS;
    cfg.max_output_tokens = count;
    ifn_infer_result_v1 res = ifn_execute(&in, &cfg, action, ms);
    if (action == 8)
        IFN_CHECK(!events && res.generated_tokens == (uint64_t)count);
}

static void ifn_chat_check(void) {
    ifn_infer_message_v1 msg;
    IFN_INFER_INIT(msg);
    msg.role = IFN_ROLE_USER;
    msg.content_present = 1;
    const char *q = "Say exactly: Hello from Budapest!";
    msg.content.data = q;
    msg.content.bytes = strlen(q);
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_CHAT;
    in.messages.data = &msg;
    in.messages.stride = sizeof msg;
    in.messages.count = 1;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL));
    cfg.max_event_bytes = 4;
    cfg.max_output_tokens = 48;
    ifn_infer_result_v1 r = ifn_execute(&in, &cfg, 0, 0);
    printf("chat=%s\n", text);
    IFN_CHECK(r.content_bytes == used && strstr(text, "Hello from Budapest") &&
              r.finish_reason == IFN_FINISH_EOS_V1);
    ifn_infer_bytes stop = {"from Budapest", 13};
    cfg.stops.data = &stop;
    cfg.stops.count = 1;
    cfg.stops.stride = sizeof stop;
    r = ifn_execute(&in, &cfg, 0, 0);
    IFN_CHECK(r.finish_reason == IFN_FINISH_STOP_STRING_V1 && !strcmp(text, "Hello "));
}

#include "client_pair.h"

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    unsigned stride = 0;
    IFN_CHECK(argc >= 3);
    if (argc >= 5) {
        IFN_CHECK(!strcmp(argv[4], "--interleave"));
        stride = 1;
        if (argc >= 6) {
            IFN_CHECK(strlen(argv[5]) == 1 && argv[5][0] >= '1' && argv[5][0] <= '3');
            stride = (unsigned)(argv[5][0] - '0');
        }
    }
    FILE *f = fopen(argv[2], "r");
    IFN_CHECK(f);
    for (size_t i = 0; i < 8192; ++i)
        IFN_CHECK(fscanf(f, "%d", &prompt[i]) == 1);
    for (size_t i = 0; i < 512; ++i)
        IFN_CHECK(fscanf(f, "%d", &expected[i]) == 1);
    fclose(f);
    const void *table = NULL;
    IFN_CHECK(!ifn_infer_get_api(1, 1, &table));
    api = (const ifn_infer_api_v1 *)table;
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    ifn_infer_model *model = NULL;
    IFN_CHECK(!api->model_create(&mc, &model, NULL));
    ifn_infer_source_v1 src;
    IFN_INFER_INIT(src);
    src.directory.data = argv[1];
    src.directory.bytes = strlen(argv[1]);
    src.format_id.data = "inkling-safetensors";
    src.format_id.bytes = strlen((const char *)src.format_id.data);
    double start = ifn_now();
    IFN_CHECK(!api->model_load(model, &src, NULL));
    printf("load=%.3f\n", ifn_now() - start);
    ifn_infer_model_info_v1 mi;
    IFN_INFER_INIT(mi);
    IFN_CHECK(!api->model_info(model, &mi, NULL) && mi.fingerprint_verified &&
              mi.resolved_device_id.bytes == 81);
    printf("devices=%.*s\n", (int)mi.resolved_device_id.bytes,
           (const char *)mi.resolved_device_id.data);
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    IFN_CHECK(!api->session_create(model, &sc, &session, NULL));
    IFN_CHECK(api->model_close(&model, NULL) == IFN_BUSY);
    start = ifn_now();
    IFN_CHECK(!api->session_prepare(session, NULL));
    printf("prepare=%.3f\n", ifn_now() - start);
    if (argc >= 4)
        ifn_pair_check(argv[3], stride);
    for (int i = 6; i < argc; ++i)
        ifn_pair_check(argv[i], stride);
    ifn_raw(8192, 512, 1, 0);
    ifn_raw(32, 4, 2, 0);
    long delays[] = {-1, 300, 4800};
    for (size_t i = 0; i < 3; i++) {
        ifn_raw(8192, 512, 0, delays[i]);
        ifn_raw(32, 4, 3, 0);
    }
    for (int a = 4; a <= 7; a++) {
        ifn_raw(32, 4, a, 0);
        ifn_raw(32, 4, 3, 0);
    }
    ifn_raw(8192, 512, 1, 0);
    ifn_raw(8192, 512, 8, 0);
    ifn_raw(32, 4, 9, 1);
    ifn_raw(32, 4, 3, 0);
    ifn_chat_check();
    IFN_CHECK(!api->session_close(&session, NULL));
    IFN_CHECK(!api->model_close(&model, NULL));
    puts("P2 passed");
}
