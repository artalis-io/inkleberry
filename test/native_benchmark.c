#include "benchmark_prompts.h"
/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "ifn_engine.h"
#include "ifn_chat.h"
#include "ifn_infer.h"
#include "ifn_infer_inkling.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "host_clock.h"
#include "sha256.h"

/* Stable configuration identity across CRT hex-float formatting conventions. */
static unsigned ifn_benchmark_float_bits(float value) {
    uint32_t bits;
    _Static_assert(sizeof value == sizeof bits, "benchmark requires binary32");
    memcpy(&bits, &value, sizeof bits);
    return (unsigned)bits;
}

static uint64_t ifn_benchmark_now(void) {
    return ifn_host_now_ns();
}

typedef struct {
    uint64_t first;
    int32_t *tokens;
    size_t count;
#ifdef IFN_BENCH_TIMESTAMPS
    uint64_t times[1024];
#endif
} ifn_benchmark_clock;

#ifndef IFN_BENCH_FACADE
static int ifn_benchmark_token(void *p, int32_t token) {
    (void)token;
    ifn_benchmark_clock *c = p;
#ifdef IFN_BENCH_TIMESTAMPS
    if (c->count >= 1024)
        return 0;
    uint64_t now = ifn_benchmark_now();
    c->times[c->count++] = now;
    if (!c->first)
        c->first = now;
#else
    if (!c->first)
        c->first = ifn_benchmark_now();
#endif
    return 1;
}

#else
static uint32_t ifn_benchmark_event(void *p, const ifn_infer_event_v1 *event) {
    ifn_benchmark_clock *clock = p;
    if (event->kind != IFN_EVENT_TOKENS || event->token_count > 128 - clock->count)
        return IFN_CALLBACK_CANCEL;
    if (!clock->first)
        clock->first = ifn_benchmark_now();
    memcpy(clock->tokens + clock->count, event->tokens,
           (size_t)event->token_count * sizeof(int32_t));
    clock->count += (size_t)event->token_count;
    return IFN_CALLBACK_CONTINUE;
}
#endif

static int ifn_benchmark_export(const char *directory) {
    char text[100000], path[4096];
    for (unsigned i = 0; i < 7; i++) {
        if (ifn_benchmark_prompt(i, text, sizeof text))
            return 2;
        int n = snprintf(path, sizeof path, "%s/%u.txt", directory, i);
        if (n < 0 || (size_t)n >= sizeof path)
            return 2;
        FILE *file = fopen(path, "wx");
        if (!file)
            return 2;
        size_t bytes = strlen(text);
        int failed = fwrite(text, 1, bytes, file) != bytes;
        if (fclose(file))
            failed = 1;
        if (failed)
            return 2;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--export-serving-workloads"))
        return ifn_benchmark_export(argv[2]);
    int serving = argc == 4 && !strcmp(argv[2], "--serving");
    unsigned selected = 0;
    if (serving) {
        if (!strcmp(argv[3], "fixed"))
            selected = 1;
        else if (!strcmp(argv[3], "adaptive"))
            selected = 2;
        else if (strcmp(argv[3], "ar"))
            return 2;
#ifdef IFN_BENCH_FACADE
        return 2;
#endif
    } else if (argc != 2)
        return 2;
#ifdef IFN_BENCH_TIMESTAMPS
    if (!serving || selected)
        return 2; /* This observer qualifies singleton AR only. */
#endif
    size_t maximum = serving ? 1024 : 96;
    ifn_tokenizer *t = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    ifn_inkling_checkpoint *cp = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *session = NULL;
    char path[2048], mtp[2048], text[160000], rendered[170000];
    int32_t ids[32768], out[1024];
    ifn_status rc = IFN_OK;
#ifdef IFN_BENCH_FACADE
    (void)cp;
    (void)weights;
    (void)session;
    (void)mtp;
    const void *raw = NULL;
    if (ifn_infer_get_api(1, 0, &raw))
        return 1;
    const ifn_infer_api_v1 *api = raw;
    ifn_infer_model *model = NULL;
    ifn_infer_session *facade = NULL;
    ifn_infer_request *request = NULL;
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
#endif
#define IFN_BENCH_TRY(call)                                                                        \
    do {                                                                                           \
        rc = (call);                                                                               \
        if (rc)                                                                                    \
            goto done;                                                                             \
    } while (0)
    if (strlen(argv[1]) > 1700)
        return 2;
    snprintf(path, sizeof path, "%s/tokenizer.json", argv[1]);
    IFN_BENCH_TRY(ifn_tokenizer_open(path, NULL, &t));
    IFN_BENCH_TRY(ifn_tokenizer_scratch_create(NULL, &scratch));
#ifndef IFN_BENCH_FACADE
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    snprintf(mtp, sizeof mtp, "%s/mtp.safetensors", argv[1]);
    IFN_BENCH_TRY(ifn_inkling_checkpoint_open(path, serving && !selected ? NULL : mtp, NULL, &cp));
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    if (serving && !selected)
        wc.with_mtp = 0;
    IFN_BENCH_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_BENCH_TRY(ifn_gpu_weights_load(weights, cp));
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = serving ? 65536 : 32768;
    IFN_BENCH_TRY(ifn_session_create(weights, &sc, NULL, &session));
#else
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    IFN_BENCH_TRY(api->defaults(IFN_DEFAULT_MODEL, &mc, &error));
    IFN_BENCH_TRY(api->defaults(IFN_DEFAULT_SESSION, &sc, &error));
    mc.weight_profile = (ifn_infer_bytes){"nvfp4-mtp", 9};
    sc.context_tokens = 32768;
    source.directory = (ifn_infer_bytes){argv[1], strlen(argv[1])};
    source.format_id = (ifn_infer_bytes){"inkling-safetensors", sizeof("inkling-safetensors") - 1};
    IFN_BENCH_TRY(api->model_create(&mc, &model, &error));
    IFN_BENCH_TRY(api->model_load(model, &source, &error));
    IFN_BENCH_TRY(api->session_create(model, &sc, &facade, &error));
    IFN_BENCH_TRY(api->session_prepare(facade, &error));
#endif
    char representation[128];
#ifndef IFN_BENCH_FACADE
    int representation_bytes =
        snprintf(representation, sizeof representation, "engine/%u/%u/%u/%u/%u", wc.mode,
                 wc.with_mtp, wc.mtp_bf16, sc.kv_format, sc.use_graphs);
#else
    int representation_bytes =
        snprintf(representation, sizeof representation, "facade/%.*s/%.*s",
                 (int)mc.weight_profile.bytes, (const char *)mc.weight_profile.data,
                 (int)sc.execution_profile.bytes, (const char *)sc.execution_profile.data);
#endif
    if (representation_bytes < 0 || (size_t)representation_bytes >= sizeof representation) {
        rc = IFN_LIMIT;
        goto done;
    }
    static const char *const ifn_benchmark_profiles[] = {"ar", "fixed", "adaptive", "sampled"};
    for (unsigned profile = serving ? selected : 0; profile < (serving ? selected + 1 : 4);
         profile++) {
        for (unsigned c = 0; c < 7; c++) {
            if (ifn_benchmark_prompt(c, text, sizeof text)) {
                rc = IFN_LIMIT;
                goto done;
            }
            size_t bytes = 0, count = 0;
            if (serving) {
                ifn_chat_message message = {0};
                message.role = IFN_CHAT_USER;
                message.content = text;
                message.content_bytes = strlen(text);
                ifn_chat_options chat = IFN_CHAT_OPTIONS_INIT;
                uint32_t prefix = 0;
                IFN_BENCH_TRY(
                    ifn_chat_encode(t, &message, 1, &chat, scratch, ids, 32768, &count, &prefix));
            } else {
                IFN_BENCH_TRY(ifn_render_user_prompt(text, strlen(text), IFN_THINK_NONE, rendered,
                                                     sizeof rendered, &bytes));
                IFN_BENCH_TRY(
                    ifn_tokenizer_encode(t, rendered, bytes, 1, scratch, ids, 32768, &count));
            }
            ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
            options.draft_tokens =
                profile == 1 || profile == 2 ? (serving && profile == 1 ? 4 : 7) : 0;
            options.adaptive = options.prompt_lookup = profile == 2;
            options.temperature = profile == 3 ? 0.7f : 0;
            options.seed = serving ? 0 : 42;
            ifn_sha256 input_hash;
            unsigned char hash[32];
            char input_sha[65], config_sha[65], settings[512];
            ifn_sha256_init(&input_hash);
            for (size_t i = 0; i < count; i++) {
                uint32_t token = (uint32_t)ids[i];
                unsigned char le[4] = {(unsigned char)token, (unsigned char)(token >> 8),
                                       (unsigned char)(token >> 16), (unsigned char)(token >> 24)};
                if (!ifn_sha256_update(&input_hash, le, sizeof le)) {
                    rc = IFN_LIMIT;
                    goto done;
                }
            }
            ifn_sha256_final(&input_hash, hash);
            ifn_sha256_hex(hash, input_sha);
            int length = snprintf(
                settings, sizeof settings, "%s/%s/%llu/%zu/%08x/%08x/%d/%llu/%u/%u/%u/%08x",
                serving ? "native-serving-v1" : "native-benchmark-v2", representation,
                (unsigned long long)sc.context_tokens, maximum,
                ifn_benchmark_float_bits(options.temperature),
                ifn_benchmark_float_bits(options.top_p), options.top_k,
                (unsigned long long)options.seed, options.draft_tokens, options.adaptive,
                options.prompt_lookup, ifn_benchmark_float_bits(options.spec_threshold));
            if (length < 0 || (size_t)length >= sizeof settings ||
                !ifn_sha256_hash(settings, (size_t)length, hash)) {
                rc = IFN_LIMIT;
                goto done;
            }
            ifn_sha256_hex(hash, config_sha);
            for (unsigned run = 0; run < 6; run++) {
#ifndef IFN_BENCH_FACADE
                IFN_BENCH_TRY(ifn_session_reset(session));
#else
                IFN_BENCH_TRY(api->session_clear_cache(facade, &error));
#endif
                ifn_benchmark_clock clock = {0};
                ifn_decode_stats stats = {0};
#ifndef IFN_BENCH_FACADE
                uint64_t start = ifn_benchmark_now();
                IFN_BENCH_TRY(ifn_session_generate_ex(session, ids, count, maximum, &options, out,
                                                      serving ? 1024 : 128, ifn_benchmark_token,
                                                      &clock, &stats));
#else
                clock.tokens = out;
                ifn_infer_request_config_v1 config;
                IFN_INFER_INIT(config);
                ifn_infer_input_v1 input;
                IFN_INFER_INIT(input);
                ifn_infer_inkling_request_v1 parameters;
                IFN_INFER_INIT(parameters);
                ifn_infer_extension_v1 ext;
                IFN_INFER_INIT(ext);
                IFN_BENCH_TRY(api->defaults(IFN_DEFAULT_REQUEST, &config, &error));
                config.output_kind = IFN_OUTPUT_RAW_TOKENS;
                config.max_output_tokens = 96;
                config.temperature = options.temperature;
                config.seed = 42;
                parameters.draft_tokens = options.draft_tokens;
                parameters.adaptive = options.adaptive;
                parameters.prompt_lookup = options.prompt_lookup;
                parameters.spec_threshold = options.spec_threshold;
                ext.id = IFN_INFER_EXT_INKLING_REQUEST;
                ext.version = 1;
                ext.payload = &parameters;
                ext.payload_bytes = sizeof parameters;
                config.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
                input.kind = IFN_INPUT_TOKENS;
                input.tokens = ids;
                input.token_count = count;
                uint64_t start = ifn_benchmark_now();
                IFN_BENCH_TRY(api->request_create(facade, &input, &config, &request, &error));
                IFN_BENCH_TRY(api->request_run(request, ifn_benchmark_event, &clock, &error));
                ifn_infer_result_v1 result;
                IFN_INFER_INIT(result);
                IFN_BENCH_TRY(api->request_result(request, &result, &error));
                stats.generation.generated_tokens = (uint32_t)result.generated_tokens;
                IFN_BENCH_TRY(api->request_close(&request, &error));
#endif
                uint64_t end = ifn_benchmark_now();
                printf("{\"workload_revision\":\"%s\","
                       "\"input_sha256\":\"%s\",\"config_sha256\":\"%s\",\"case\":%u,\"profile\":"
                       "\"%s\",\"run\":%u,\"warmup\":%s,\"prompt_tokens\":"
                       "%zu,\"elapsed_ns\":%llu,\"first_token_ns\":%llu,\"generated\":%u,"
                       "\"drafts\":%u,\"accepted\":%u,\"tokens\":[",
                       serving ? "native-serving-v1" : "native-benchmark-v2", input_sha, config_sha,
                       c, ifn_benchmark_profiles[profile], run, run ? "false" : "true", count,
                       (unsigned long long)(end - start),
                       (unsigned long long)(clock.first ? clock.first - start : 0),
                       stats.generation.generated_tokens, stats.total_drafts,
                       stats.accepted_drafts);
                for (uint32_t i = 0; i < stats.generation.generated_tokens; i++)
                    printf("%s%d", i ? "," : "", out[i]);
                if (serving) {
                    ifn_decode_info info = IFN_DECODE_INFO_INIT;
#ifndef IFN_BENCH_FACADE
                    IFN_BENCH_TRY(ifn_session_decode_info(session, &info));
#endif
                    printf("]");
#ifdef IFN_BENCH_TIMESTAMPS
                    if (clock.count != stats.generation.generated_tokens) {
                        rc = IFN_LIMIT;
                        goto done;
                    }
                    printf(",\"token_times_ns\":[");
                    for (size_t i = 0; i < clock.count; i++)
                        printf("%s%llu", i ? "," : "",
                               (unsigned long long)(clock.times[i] - start));
                    printf("]");
#endif
                    printf(
                        ",\"steps\":%u,\"lookup_steps\":%u,\"draft_launches\":%u,\"finish\":%u}\n",
                        stats.speculative_steps, info.lookup_steps, info.draft_launches,
                        stats.generation.finish_reason);
                } else
                    puts("]}");
                fflush(stdout);
            }
        }
    }
done:
    if (rc)
        fprintf(stderr, "benchmark: %s: %s\n", ifn_status_string(rc), ifn_last_error());
#ifndef IFN_BENCH_FACADE
    if (ifn_session_destroy(&session))
        rc = IFN_GPU_ERROR;
    if (ifn_gpu_weights_destroy(&weights))
        rc = IFN_GPU_ERROR;
    ifn_inkling_checkpoint_close(cp);
#else
    if (rc)
        fprintf(stderr, "facade: %s %.*s\n", ifn_status_string(rc), (int)error.message_bytes,
                error.message);
    if (api->request_close(&request, NULL))
        rc = IFN_GPU_ERROR;
    if (api->session_close(&facade, NULL))
        rc = IFN_GPU_ERROR;
    if (api->model_close(&model, NULL))
        rc = IFN_GPU_ERROR;
#endif
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(t);
    return rc ? 1 : 0;
}
