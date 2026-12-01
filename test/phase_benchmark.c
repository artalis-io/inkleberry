/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Measurement-only consumer of the existing synchronized prefill observer. */
#include "ifn.h"
#include "engine_control.h"
#include "host_clock.h"
#include "sha256.h"
#include "phase_observer.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_PHASE_INPUT (1024u * 1024u)
#define IFN_PHASE_CONTENT (256u * 1024u)
#define IFN_PHASE_OUTPUT 1536u

typedef struct {
    ifn_phase_observer phase;
    ifn_stream *stream;
    char *text;
    int32_t tokens[IFN_PHASE_OUTPUT];
    size_t bytes, count;
    uint64_t first;
    unsigned invalid, timed_tokens;
    uint64_t token_times[IFN_PHASE_OUTPUT];
} ifn_phase_clock;

static int ifn_phase_text(void *context, uint32_t channel, const char *text, size_t bytes) {
    ifn_phase_clock *c = context;
    if (channel != IFN_STREAM_CONTENT || bytes > IFN_PHASE_CONTENT - c->bytes) {
        c->invalid = 1;
        return 0;
    }
    memcpy(c->text + c->bytes, text, bytes);
    c->bytes += bytes;
    return 1;
}

static int ifn_phase_token(void *context, int32_t token) {
    ifn_phase_clock *c = context;
    uint64_t now = c->timed_tokens || !c->first ? ifn_host_now_ns() : 0;
    if (!c->first)
        c->first = now;
    if (c->count == IFN_PHASE_OUTPUT) {
        c->invalid = 1;
        return 0;
    }
    if (c->timed_tokens)
        c->token_times[c->count] = now;
    c->tokens[c->count++] = token;
    if (ifn_stream_push_token(c->stream, token)) {
        c->invalid = 1;
        return 0;
    }
    return 1;
}

static void ifn_phase_progress(void *context, uint64_t tokens) {
    ifn_phase_clock *c = context;
    ifn_phase_observe(&c->phase, tokens, ifn_host_now_ns());
}

static bool ifn_phase_cancelled(void *context) {
    const ifn_phase_clock *c = context;
    return c->invalid || c->phase.invalid;
}

static void ifn_phase_hash(const int32_t *tokens, size_t count, char hex[65]) {
    ifn_sha256 hash;
    unsigned char result[32];
    ifn_sha256_init(&hash);
    for (size_t i = 0; i < count; i++) {
        uint32_t t = (uint32_t)tokens[i];
        unsigned char le[4] = {(unsigned char)t, (unsigned char)(t >> 8), (unsigned char)(t >> 16),
                               (unsigned char)(t >> 24)};
        (void)ifn_sha256_update(&hash, le, 4);
    }
    ifn_sha256_final(&hash, result);
    ifn_sha256_hex(result, hex);
}

static void ifn_phase_json(const char *text, size_t bytes) {
    putchar('"');
    for (size_t i = 0; i < bytes; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == '"' || c == '\\') {
            putchar('\\');
            putchar(c);
        } else if (c < 32)
            printf("\\u%04x", (unsigned)c);
        else
            putchar(c);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    int tradeoff = argc == 6 || argc == 7;
    if ((argc != 4 && argc != 6 && argc != 7) || strlen(argv[1]) > 1700 || strlen(argv[3]) > 1700 ||
        (tradeoff && (strcmp(argv[2], "ar") || strcmp(argv[5], "tradeoff"))) ||
        (argc == 7 && strcmp(argv[6], "copy-8192")))
        return 2;
    unsigned profile;
    if (!strcmp(argv[2], "ar"))
        profile = 0;
    else if (!strcmp(argv[2], "fixed"))
        profile = 1;
    else if (!strcmp(argv[2], "adaptive"))
        profile = 2;
    else
        return 2;
    ifn_weight_mode mode = IFN_WEIGHT_NVFP4;
    if (tradeoff) {
        if (!strcmp(argv[4], "exact"))
            mode = IFN_WEIGHT_EXACT;
        else if (!strcmp(argv[4], "fp8"))
            mode = IFN_WEIGHT_FP8;
        else if (strcmp(argv[4], "nvfp4"))
            return 2;
    }
    ifn_status status = IFN_OK;
    ifn_tokenizer *t = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *session = NULL;
    ifn_stream *stream = NULL;
    char path[2048], mtp[2048];
    char *text = malloc(IFN_PHASE_INPUT + 1), *content = malloc(IFN_PHASE_CONTENT);
    int32_t *ids = malloc(65536 * sizeof *ids);
    ifn_phase_clock clock = {0};
#define IFN_PHASE_TRY(call)                                                                        \
    do {                                                                                           \
        status = (call);                                                                           \
        if (status)                                                                                \
            goto done;                                                                             \
    } while (0)
    if (!text || !content || !ids) {
        status = IFN_OUT_OF_MEMORY;
        goto done;
    }
    snprintf(path, sizeof path, "%s/tokenizer.json", argv[1]);
    IFN_PHASE_TRY(ifn_tokenizer_open(path, NULL, &t));
    IFN_PHASE_TRY(ifn_tokenizer_scratch_create(NULL, &scratch));
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    snprintf(mtp, sizeof mtp, "%s/mtp.safetensors", argv[1]);
    IFN_PHASE_TRY(ifn_inkling_checkpoint_open(path, profile ? mtp : NULL, NULL, &checkpoint));
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    wc.with_mtp = profile != 0;
    wc.mode = mode;
    IFN_PHASE_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_PHASE_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_inkling_checkpoint_close(checkpoint);
    checkpoint = NULL;
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = 65536;
    sc.kv_format = IFN_KV_FP8;
    sc.use_graphs = 1;
    IFN_PHASE_TRY(ifn_session_create(weights, &sc, NULL, &session));
    ifn_stream_options so = IFN_STREAM_OPTIONS_INIT;
    IFN_PHASE_TRY(ifn_stream_create(t, &so, NULL, ifn_phase_text, &clock, &stream));
    if (tradeoff) {
        printf("{\"revision\":\"tradeoff-ready-v1\",\"weight_mode\":%u}\n", mode);
        fflush(stdout);
    }
    const char *original[] = {"copy", "code", "prose"};
    const char *heldout[] = {"json", "copy", "code", "prose"};
    const char **kinds = tradeoff ? heldout : original;
    const unsigned targets[] = {0, 8192, 32768};
    for (unsigned kind = 0; kind < (tradeoff ? 4u : 3u); kind++) {
        for (unsigned target = 0; target < 3; target++) {
            if (argc == 7 && (kind != 1 || target != 1))
                continue;
            snprintf(path, sizeof path, "%s/%s-%u.txt", argv[3], kinds[kind], targets[target]);
            FILE *input = fopen(path, "rb");
            if (!input) {
                status = IFN_IO;
                goto done;
            }
            size_t bytes = fread(text, 1, IFN_PHASE_INPUT + 1, input);
            int invalid = ferror(input) || bytes > IFN_PHASE_INPUT || memchr(text, 0, bytes);
            fclose(input);
            if (invalid) {
                status = IFN_LIMIT;
                goto done;
            }
            ifn_chat_message message = {0};
            message.role = IFN_CHAT_USER;
            message.content = text;
            message.content_bytes = bytes;
            ifn_chat_options chat = IFN_CHAT_OPTIONS_INIT;
            size_t count = 0;
            uint32_t prefix = 0;
            IFN_PHASE_TRY(
                ifn_chat_encode(t, &message, 1, &chat, scratch, ids, 65536, &count, &prefix));
            if (!count || count > 65536 - IFN_PHASE_OUTPUT) {
                status = IFN_LIMIT;
                goto done;
            }
            char input_hash[65];
            ifn_phase_hash(ids, count, input_hash);
            ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
            options.draft_tokens = profile == 1 ? 4 : profile == 2 ? 7 : 0;
            options.adaptive = options.prompt_lookup = profile == 2;
            for (unsigned repetition = 0; repetition < 6; repetition++) {
                IFN_PHASE_TRY(ifn_session_reset(session));
                memset(&clock, 0, sizeof clock);
                clock.stream = stream;
                clock.text = content;
                clock.timed_tokens = (unsigned)tradeoff;
                clock.phase.expected = count;
                IFN_PHASE_TRY(ifn_stream_reset(stream, ifn_phase_text, &clock));
                ifn_decode_stats stats = {0};
                ifn_run_control control = {ifn_phase_cancelled, &clock, ifn_phase_progress};
                uint64_t begin = ifn_host_now_ns();
                IFN_PHASE_TRY(ifn_session_generate_controlled(session, ids, count, IFN_PHASE_OUTPUT,
                                                              &options, ifn_phase_token, &clock,
                                                              &stats, &control));
                IFN_PHASE_TRY(ifn_stream_finish(stream, IFN_STREAM_LENGTH));
                uint64_t end = ifn_host_now_ns();
                if (clock.invalid || clock.count != stats.generation.generated_tokens ||
                    !ifn_phase_valid(&clock.phase, begin, clock.first, end)) {
                    status = IFN_INVALID_ARGUMENT;
                    goto done;
                }
                ifn_stream_info info = IFN_STREAM_INFO_INIT;
                ifn_decode_info detail = IFN_DECODE_INFO_INIT;
                IFN_PHASE_TRY(ifn_stream_get_info(stream, &info));
                IFN_PHASE_TRY(ifn_session_decode_info(session, &detail));
                char output_hash[65];
                ifn_phase_hash(clock.tokens, clock.count, output_hash);
                printf(
                    "{\"revision\":\"%s\",\"kind\":\"%s\",\"target\":%u,\"profile\":\"%s\","
                    "\"run\":%u,\"warmup\":%s,\"prompt_tokens\":%zu,\"generated_tokens\":%zu,"
                    "\"input_sha256\":\"%s\",\"output_sha256\":\"%s\",\"setup_ns\":%" PRIu64 ","
                    "\"prefill_ns\":%" PRIu64 ",\"decode_ns\":%" PRIu64 ",\"total_ns\":%" PRIu64 ","
                    "\"first_token_ns\":%" PRIu64 ",\"finish\":%u,\"replacements\":%" PRIu64 ","
                    "\"drafts\":%u,\"accepted\":%u,\"steps\":%u,\"lookup_steps\":%u,\"content\":",
                    tradeoff ? "precision-tradeoff-v1" : "phase-v1", kinds[kind], targets[target],
                    argv[2], repetition, repetition ? "false" : "true", count, clock.count,
                    input_hash, output_hash, clock.phase.start - begin,
                    clock.phase.end - clock.phase.start, end - clock.phase.end, end - begin,
                    clock.first - begin, stats.generation.finish_reason, info.utf8_replacements,
                    stats.total_drafts, stats.accepted_drafts, stats.speculative_steps,
                    detail.lookup_steps);
                ifn_phase_json(content, clock.bytes);
                if (tradeoff) {
                    unsigned char sum[32];
                    char content_hash[65];
                    if (!ifn_sha256_hash(content, clock.bytes, sum)) {
                        status = IFN_INVALID_ARGUMENT;
                        goto done;
                    }
                    ifn_sha256_hex(sum, content_hash);
                    printf(",\"weight_mode\":%u,\"kv_format\":%u,\"graphs\":true,"
                           "\"content_sha256\":\"%s\",\"tokens\":[",
                           mode, sc.kv_format, content_hash);
                    for (size_t i = 0; i < clock.count; i++)
                        printf("%s%d", i ? "," : "", clock.tokens[i]);
                    printf("],\"itl_ns\":[");
                    for (size_t i = 1; i < clock.count; i++)
                        printf("%s%" PRIu64, i > 1 ? "," : "",
                               clock.token_times[i] - clock.token_times[i - 1]);
                    printf("]");
                }
                puts("}");
                fflush(stdout);
            }
        }
    }
done:
    if (status)
        fprintf(stderr, "phase benchmark: %s: %s\n", ifn_status_string(status), ifn_last_error());
    if (ifn_stream_destroy(&stream))
        status = IFN_IO;
    if (ifn_session_destroy(&session))
        status = IFN_GPU_ERROR;
    if (ifn_gpu_weights_destroy(&weights))
        status = IFN_GPU_ERROR;
    ifn_inkling_checkpoint_close(checkpoint);
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(t);
    free(ids);
    free(content);
    free(text);
    return status ? 1 : 0;
}
