/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Diagnostic only. AR generation is unchanged; replay its final head into
 * separate buffers at the first differing token under an identical HF prefix.
 * Every observed run must reproduce an unobserved fresh-cache run exactly. */
#include "engine_internal.h"
#include "sha256.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_PROBE_OUTPUT 1536u
#define IFN_PROBE_PROMPT 16384u
#define IFN_PROBE_NONE ((unsigned)-1)

typedef struct {
    ifn_session *session;
    const char *directory;
    unsigned which, prompt_count, reference_count, emitted, first, enabled, failed;
    int32_t prompt[IFN_PROBE_PROMPT], reference[IFN_PROBE_OUTPUT];
    int32_t generated[2][IFN_PROBE_OUTPUT];
    void *buffers[4];
    float logits[IFN_INKLING_VOCAB], norm[8 * IFN_INKLING_HIDDEN];
} ifn_probe_context;

static int ifn_probe_file(ifn_probe_context *c, const char *suffix, const void *data, size_t size) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/case-%u.%s", c->directory, c->which, suffix);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int failed = fwrite(data, 1, size, f) != size;
    return fclose(f) || failed;
}

static int ifn_probe_token(void *pointer, int32_t token) {
    ifn_probe_context *c = pointer;
    ifn_session *s = c->session;
    if (c->first == IFN_PROBE_NONE &&
        (c->emitted >= c->reference_count || token != c->reference[c->emitted])) {
        c->first = c->emitted;
        if (c->enabled) {
            unsigned width = c->emitted ? 1 : (c->prompt_count - 1) % 8 + 1;
            unsigned row = width - 1;
            if (ifn_cuda_stream_sync(s->stream) ||
                ifn_cuda_memcpy_d2h(c->norm, s->mlp_normed,
                                    (size_t)width * IFN_INKLING_HIDDEN * sizeof(float))) {
                c->failed = 1;
                return 0;
            }
            /* Existing diagnostic mechanism from logit_boundary.c: borrowed
             * norm/position/weights, independent destinations, no state writes. */
            ifn_launch_lm_head_argmax(&s->model.unembed, s->mlp_normed, c->buffers[0],
                                      c->buffers[1], c->buffers[2], c->buffers[3], NULL, s->d_pos,
                                      NULL, NULL, NULL, NULL, NULL, 0, (int32_t)width, s->stream);
            if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream) ||
                ifn_cuda_memcpy_d2h(c->logits,
                                    (const float *)c->buffers[1] + (size_t)row * IFN_INKLING_VOCAB,
                                    sizeof c->logits)) {
                c->failed = 1;
                return 0;
            }
            float maximum = -INFINITY;
            for (unsigned i = 0; i < IFN_INKLING_VOCAB; i++) {
                if (!isfinite(c->logits[i])) {
                    c->failed = 1;
                    return 0;
                }
                if (c->logits[i] > maximum)
                    maximum = c->logits[i];
            }
            if (token < 0 || token >= IFN_INKLING_VOCAB || c->logits[token] != maximum ||
                ifn_probe_file(c, "logits.f32", c->logits, sizeof c->logits) ||
                ifn_probe_file(c, "norm.f32", c->norm,
                               (size_t)width * IFN_INKLING_HIDDEN * sizeof(float))) {
                c->failed = 1;
                return 0;
            }
        }
    }
    c->emitted++;
    return 1;
}

static void ifn_probe_hash(const int32_t *ids, unsigned count, char hex[65]) {
    ifn_sha256 hash;
    unsigned char sum[32];
    ifn_sha256_init(&hash);
    for (unsigned i = 0; i < count; i++) {
        uint32_t t = (uint32_t)ids[i];
        unsigned char le[4] = {(unsigned char)t, (unsigned char)(t >> 8), (unsigned char)(t >> 16),
                               (unsigned char)(t >> 24)};
        (void)ifn_sha256_update(&hash, le, 4);
    }
    ifn_sha256_final(&hash, sum);
    ifn_sha256_hex(sum, hex);
}

static int ifn_probe_unsigned(FILE *input, unsigned maximum, unsigned *out) {
    char text[16];
    if (fscanf(input, "%15s", text) != 1 || strlen(text) == 15)
        return 1;
    for (size_t i = 0; text[i]; i++)
        if (text[i] < '0' || text[i] > '9')
            return 1;
    errno = 0;
    unsigned long long value = strtoull(text, NULL, 10);
    if (errno || value > maximum)
        return 1;
    *out = (unsigned)value;
    return 0;
}

static int ifn_precision_probe_main(int argc, char **argv) {
    if (argc != 6 || strlen(argv[1]) > 1700 || strlen(argv[3]) > 1700)
        return 2;
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    wc.mode = !strcmp(argv[4], "nvfp4") ? IFN_WEIGHT_NVFP4 : IFN_WEIGHT_EXACT;
    if (strcmp(argv[4], "nvfp4") && strcmp(argv[4], "exact"))
        return 2;
    wc.with_mtp = 0;
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = 65536;
    sc.use_graphs = 1;
    sc.kv_format = !strcmp(argv[5], "fp8") ? IFN_KV_FP8 : IFN_KV_BF16;
    if (strcmp(argv[5], "fp8") && strcmp(argv[5], "bf16"))
        return 2;
    int failed = 0;
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *session = NULL;
    FILE *input = NULL;
    ifn_probe_context *c = calloc(1, sizeof *c);
    char path[2048];
#define IFN_PROBE_TRY(x)                                                                           \
    do {                                                                                           \
        if ((x)) {                                                                                 \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_PROBE_TRY(!c);
    c->directory = argv[3];
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    IFN_PROBE_TRY(ifn_inkling_checkpoint_open(path, NULL, NULL, &checkpoint));
    IFN_PROBE_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_PROBE_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_inkling_checkpoint_close(checkpoint);
    checkpoint = NULL;
    IFN_PROBE_TRY(ifn_session_create(weights, &sc, NULL, &session));
    c->session = session;
    const size_t sizes[] = {8 * sizeof(float), 8 * IFN_INKLING_VOCAB * sizeof(float),
                            8 * 1024 * sizeof(float), 8 * 1024 * sizeof(float)};
    for (unsigned i = 0; i < 4; i++)
        IFN_PROBE_TRY(ifn_cuda_malloc(&c->buffers[i], sizes[i]));
    input = fopen(argv[2], "r");
    IFN_PROBE_TRY(!input);
    for (unsigned which = 0; which < 2; which++) {
        unsigned identifier;
        IFN_PROBE_TRY(ifn_probe_unsigned(input, 1, &identifier) || identifier != which ||
                      ifn_probe_unsigned(input, IFN_PROBE_PROMPT, &c->prompt_count) ||
                      !c->prompt_count ||
                      ifn_probe_unsigned(input, IFN_PROBE_OUTPUT, &c->reference_count) ||
                      !c->reference_count);
        c->which = which;
        for (unsigned i = 0; i < c->prompt_count; i++) {
            unsigned token;
            IFN_PROBE_TRY(ifn_probe_unsigned(input, IFN_INKLING_VOCAB - 1, &token));
            c->prompt[i] = (int32_t)token;
        }
        for (unsigned i = 0; i < c->reference_count; i++) {
            unsigned token;
            IFN_PROBE_TRY(ifn_probe_unsigned(input, IFN_INKLING_VOCAB - 1, &token));
            c->reference[i] = (int32_t)token;
        }
        unsigned generated[2], first[2], finish[2];
        for (unsigned run = 0; run < 2; run++) {
            IFN_PROBE_TRY(ifn_session_reset(session));
            c->enabled = run;
            c->first = IFN_PROBE_NONE;
            c->emitted = c->failed = 0;
            ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
            ifn_decode_stats stats;
            IFN_PROBE_TRY(ifn_session_generate_ex(session, c->prompt, c->prompt_count,
                                                  IFN_PROBE_OUTPUT, &options, c->generated[run],
                                                  IFN_PROBE_OUTPUT, ifn_probe_token, c, &stats));
            generated[run] = stats.generation.generated_tokens;
            first[run] = c->first;
            finish[run] = stats.generation.finish_reason;
            IFN_PROBE_TRY(c->failed || c->emitted != generated[run]);
        }
        IFN_PROBE_TRY(generated[0] != generated[1] || first[0] != first[1] ||
                      finish[0] != finish[1] ||
                      memcmp(c->generated[0], c->generated[1], generated[0] * sizeof(int32_t)));
        char prompt_hash[65], reference_hash[65];
        ifn_probe_hash(c->prompt, c->prompt_count, prompt_hash);
        ifn_probe_hash(c->reference, c->reference_count, reference_hash);
        printf("{\"kind\":\"precision-result\",\"case\":%u,\"weight_mode\":%u,\"kv_format\":%u,"
               "\"graphs\":true,\"prompt_tokens\":%u,\"prompt_sha256\":\"%s\","
               "\"reference_sha256\":\"%s\",\"capture_preserved_output\":true,\"runs\":2,"
               "\"finish\":%u,\"first_divergence\":",
               which, wc.mode, sc.kv_format, c->prompt_count, prompt_hash, reference_hash,
               finish[0]);
        if (first[0] == IFN_PROBE_NONE)
            fputs("null", stdout);
        else
            printf("%u", first[0]);
        fputs(",\"tokens\":[", stdout);
        for (unsigned i = 0; i < generated[0]; i++)
            printf("%s%d", i ? "," : "", c->generated[0][i]);
        puts("]}");
        fflush(stdout);
    }
    int trailing;
    do {
        trailing = fgetc(input);
    } while (trailing == ' ' || trailing == '\n' || trailing == '\r' || trailing == '\t');
    IFN_PROBE_TRY(trailing != EOF || ferror(input));
done:
    if (failed)
        fprintf(stderr, "precision probe failed: %s\n", ifn_last_error());
    if (input && fclose(input))
        failed = 1;
    if (c)
        for (unsigned i = 0; i < 4; i++)
            if (c->buffers[i] && ifn_cuda_free(c->buffers[i]))
                failed = 1;
    free(c);
    if (ifn_session_destroy(&session))
        failed = 1;
    if (ifn_gpu_weights_destroy(&weights))
        failed = 1;
    ifn_inkling_checkpoint_close(checkpoint);
    return failed;
}

#ifndef IFN_TEST_PRECISION_EMBEDDED
int main(int argc, char **argv) {
    return ifn_precision_probe_main(argc, argv);
}
#endif
