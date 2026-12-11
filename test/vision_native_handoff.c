/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Native FP32 encoder -> released decoder qualification. No HTTP/provider. */
#include "engine_internal.h"
#include "engine_vision_internal.h"
#include "vision_override.h"
#include "sha256.h"
#include "host_clock.h"
#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#define IFN_VISION_PROMPT 2065u
static ifn_vision_test_attachment *ifn_vision_active;
static ifn_vision_test_attachment ifn_vision_oracle;
static const char *ifn_vision_directory;
static unsigned ifn_vision_case;
static int32_t ifn_vision_heads[7];
static bool ifn_vision_oracle_mode, ifn_vision_capture;

static int ifn_vision_write(const char *stage, unsigned position, const void *data, size_t size) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/case-%u-p%u-%s.f32", ifn_vision_directory,
                     ifn_vision_case, position, stage);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int bad = fwrite(data, 1, size, f) != size;
    return fclose(f) || bad;
}

void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    if (!ifn_vision_capture || !ifn_vision_active || s->status != IFN_OK)
        return;
    bool embedding = !strcmp(stage, "embedding");
    bool take =
        embedding || (visit == 48 && !strcmp(stage, "final_norm")) ||
        (visit == 0 && (!strcmp(stage, "attention_input") || !strcmp(stage, "key_projection")));
    if (!take)
        return;
    if (batch < 1 || batch > 2048 || width != (!strcmp(stage, "key_projection") ? 1024u : 2304u) ||
        ifn_cuda_stream_sync(s->stream)) {
        s->status = IFN_GPU_ERROR;
        return;
    }
    if (embedding && ifn_vision_active->span.count) {
        size_t block, image, count;
        if (ifn_vision_span_overlap(ifn_vision_active->span, (size_t)s->position, (size_t)batch,
                                    &block, &image, &count) != IFN_OK) {
            s->status = IFN_FORMAT;
            return;
        }
        float row[2304];
        for (size_t i = 0; !ifn_vision_oracle_mode && i < count; ++i) {
            if (ifn_cuda_memcpy_d2h(row, data + (block + i) * 2304, sizeof row) ||
                memcmp(row, ifn_vision_active->features + (image + i) * 2304, sizeof row)) {
                s->status = IFN_FORMAT;
                return;
            }
        }
        if (count) {
            ifn_vision_active->injected += count;
            ifn_vision_active->paths |= batch > 8 ? 1u : batch > 1 ? 2u : 4u;
        }
        if (ifn_vision_oracle_mode &&
            ifn_vision_test_inject(&ifn_vision_oracle, (size_t)s->position, (size_t)batch,
                                   (float *)data, ifn_cuda_memcpy_h2d) != IFN_OK) {
            s->status = IFN_GPU_ERROR;
            return;
        }
    }
    float row[2304];
    for (int32_t i = 0; i < batch; ++i) {
        unsigned pos = (unsigned)(s->position + i);
        if (pos != 0 && !(pos >= 2046 && pos <= 2051) && pos < 2060)
            continue;
        if (ifn_cuda_memcpy_d2h(row, data + (size_t)i * width, width * sizeof(float)) ||
            ifn_vision_write(stage, pos, row, width * sizeof(float))) {
            s->status = IFN_IO;
            return;
        }
    }
}

static int ifn_vision_read(const char *folder, const char *name, void *out, size_t bytes,
                           const char *pin) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", folder, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    int bad = fread(out, 1, bytes, f) != bytes || fgetc(f) != EOF;
    if (fclose(f))
        bad = 1;
    if (pin && !bad) {
        unsigned char sha[32];
        char hex[65];
        if (!ifn_sha256_hash(out, bytes, sha))
            return 1;
        ifn_sha256_hex(sha, hex);
        bad = strcmp(pin, hex) != 0;
    }
    return bad;
}

static int ifn_vision_unsigned(FILE *f, unsigned limit, unsigned *out) {
    char text[24], *end;
    if (fscanf(f, "%23s", text) != 1 || strlen(text) == 23 || *text < '0' || *text > '9')
        return 1;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || *end || value > limit)
        return 1;
    *out = (unsigned)value;
    return 0;
}

static int ifn_vision_golden(ifn_session *s, const int32_t *prompt, unsigned n,
                             const int32_t *expected, unsigned count) {
    int32_t actual[64];
    ifn_decode_options o = IFN_DECODE_OPTIONS_INIT;
    ifn_decode_stats stats = {0};
    o.seed = 42;
    if (ifn_vision_active || ifn_session_reset(s) ||
        ifn_session_generate_ex(s, prompt, n, count, &o, actual, 64, NULL, NULL, &stats))
        return 1;
    return stats.generation.generated_tokens != count ||
           memcmp(actual, expected, count * sizeof(int32_t));
}

#define IFN_TRY(call)                                                                              \
    do {                                                                                           \
        if ((call)) {                                                                              \
            fprintf(stderr, "native vision:%d: %s\n", __LINE__, ifn_last_error());                 \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)

typedef struct {
    bool cancel;
    unsigned polls, tokens;
} ifn_vision_cancel_state;

static bool ifn_vision_poll(void *p) {
    return ((ifn_vision_cancel_state *)p)->cancel;
}

static bool ifn_vision_cancel_encoder(void *p) {
    ifn_vision_cancel_state *state = p;
    if (++state->polls >= 3)
        state->cancel = true;
    return state->cancel;
}

static void ifn_vision_cancel_prefill(void *p, uint64_t count) {
    if (count >= 2048)
        ((ifn_vision_cancel_state *)p)->cancel = true;
}

static int ifn_vision_cancel_decode(void *p, int32_t token) {
    (void)token;
    ifn_vision_cancel_state *c = p;
    if (++c->tokens == 2)
        c->cancel = true;
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 6)
        return 2; /* MODEL FP32_REFERENCE GOLDEN PROMPTS NEW_EMPTY_OUTPUT */
    ifn_vision_directory = argv[5];
    int failed = 1;
    ifn_safetensors *file = NULL;
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *s = NULL;
    ifn_vision_patch_owner *encoder = NULL;
    float tiny[4 * 4800];
    float *logo = NULL;
    float *logits = NULL;
    FILE *f = NULL;
    ifn_vision_test_attachment native = {0}, reference = {0};
    unsigned mode = 0, kv = 0, prompt_count = 0, golden_count = 0, value = 0;
    int32_t prompt[4096], golden[64], ids[4096], output[128];
    char path[2048];
    IFN_TRY(ifn_vision_read(argv[2], "case-02.canonical.f32", tiny, sizeof tiny,
                            "bc978c1c481157e3e2e143dd2b8e7c99ecf6506dfd039ed5dab92486aeb2e10d"));
    IFN_TRY(ifn_vision_read(argv[2], "case-02-stage-27.f32", reference.features,
                            sizeof reference.features,
                            "cd009391ad05d8b67934b03d11d872fb62a80d33dfe11d373160cfbf81961b12"));
    IFN_TRY(ifn_vision_bf16_features(reference.features, 4 * 2304));
    f = fopen(argv[3], "rb");
    IFN_TRY(!f);
    IFN_TRY(ifn_vision_unsigned(f, 2, &mode) || (mode != 0 && mode != 2) ||
            ifn_vision_unsigned(f, 1, &kv) || ifn_vision_unsigned(f, 4096, &prompt_count) ||
            !prompt_count || ifn_vision_unsigned(f, 64, &golden_count) || !golden_count);
    for (unsigned i = 0; i < prompt_count + golden_count; ++i) {
        IFN_TRY(ifn_vision_unsigned(f, 200057, &value));
        if (i < prompt_count)
            prompt[i] = (int32_t)value;
        else
            golden[i - prompt_count] = (int32_t)value;
    }
    IFN_TRY(fclose(f));
    f = NULL;
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    wc.mode = mode;
    wc.with_mtp = 0;
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = 8192;
    sc.use_graphs = 0;
    sc.kv_format = kv;
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    IFN_TRY(ifn_inkling_checkpoint_open(path, NULL, NULL, &checkpoint));
    IFN_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_inkling_checkpoint_close(checkpoint);
    checkpoint = NULL;
    IFN_TRY(ifn_session_create(weights, &sc, NULL, &s));
    IFN_TRY(ifn_safetensors_open(path, NULL, &file));
    ifn_vision_patch_backend backend = ifn_vision_fp32_cuda_backend();
    IFN_TRY(ifn_vision_patch_create_profile(512, 0, NULL, &backend, IFN_VISION_FP32, &encoder));
    IFN_TRY(ifn_vision_patch_prepare(encoder, file));
    IFN_TRY(ifn_vision_encoder_prepare(encoder, file, 64));
    ifn_safetensors_close(file);
    file = NULL;
    IFN_TRY(ifn_vision_encoder_run(encoder, 2, 2, tiny, 4 * 4800, NULL, NULL, NULL, NULL));
    IFN_TRY(ifn_vision_encoder_read(encoder, native.features, sizeof native.features));
    IFN_TRY(ifn_vision_bf16_features(native.features, 4 * 2304));
    IFN_TRY(ifn_vision_golden(s, prompt, prompt_count, golden, golden_count));
    logits = malloc(200058 * sizeof(float));
    IFN_TRY(!logits);
    for (ifn_vision_case = 0; ifn_vision_case < 7; ++ifn_vision_case) {
        for (unsigned i = 0; i < IFN_VISION_PROMPT; ++i)
            ids[i] = 40;
        native.span =
            (ifn_vision_span){ifn_vision_case % 2 ? 2061 : 2047, ifn_vision_case < 6 ? 4 : 0, 0};
        native.injected = 0;
        native.paths = 0;
        ifn_vision_oracle.span = native.span;
        ifn_vision_oracle.injected = 0;
        ifn_vision_oracle.paths = 0;
        for (size_t i = 0; i < native.span.count; ++i)
            ids[native.span.first + i] = IFN_VISION_PLACEHOLDER;
        ifn_vision_oracle_mode = ifn_vision_case >= 2 && ifn_vision_case < 6;
        memcpy(ifn_vision_oracle.features,
               ifn_vision_case < 4 ? native.features : reference.features, sizeof native.features);
        ifn_vision_active = &native;
        ifn_vision_capture = true;
        ifn_decode_options opt = IFN_DECODE_OPTIONS_INIT;
        opt.seed = 42;
        ifn_decode_stats stats = {0};
        ifn_vision_request request = {encoder, 1, {{tiny, 2, 2, 4 * 4800, native.span}}};
        IFN_TRY(ifn_vision_case < 2
                    ? ifn_session_generate_image(s, ids, IFN_VISION_PROMPT, 1, &opt, &request,
                                                 output, 128, NULL, NULL, &stats, NULL)
                    : ifn_session_generate_ex(s, ids, IFN_VISION_PROMPT, 1, &opt, output, 128, NULL,
                                              NULL, &stats));
        IFN_TRY(s->vision || s->position != IFN_VISION_PROMPT ||
                stats.generation.prompt_tokens != IFN_VISION_PROMPT);
        IFN_TRY(ifn_vision_case < 6 &&
                (native.injected != 4 || native.paths != (ifn_vision_case % 2 ? 6u : 3u)));
        ifn_vision_heads[ifn_vision_case] = output[0];
        const int32_t forced[] = {40, 12, 309, 17};
        for (unsigned i = 0; i < 4; ++i) {
            IFN_TRY(ifn_session_logits(s, forced + i, 1, 0, logits, 200058));
            IFN_TRY(ifn_vision_write("logits", 2065 + i, logits, 200058 * sizeof(float)));
        }
        ifn_vision_capture = false;
        ifn_vision_active = NULL;
        IFN_TRY(ifn_vision_golden(s, prompt, prompt_count, golden, golden_count));
    }
    /* Cancellation at encoding, partial image prefill, and generated-token stages. */
    for (unsigned i = 0; i < IFN_VISION_PROMPT; ++i)
        ids[i] = 40;
    for (unsigned i = 0; i < 4; ++i)
        ids[2047 + i] = IFN_VISION_PLACEHOLDER;
    ifn_vision_request request = {encoder, 1, {{tiny, 2, 2, 4 * 4800, {2047, 4, 0}}}};
    for (unsigned which = 0; which < 3; ++which) {
        ifn_vision_cancel_state state = {0};
        ifn_run_control control = {which == 0 ? ifn_vision_cancel_encoder : ifn_vision_poll, &state,
                                   which == 1 ? ifn_vision_cancel_prefill : NULL};
        ifn_decode_stats stats = {0};
        IFN_TRY(ifn_session_generate_image(s, ids, IFN_VISION_PROMPT, 8, NULL, &request, output,
                                           128, which == 2 ? ifn_vision_cancel_decode : NULL,
                                           &state, &stats, &control) != IFN_CANCELLED);
        IFN_TRY(s->vision || s->poisoned);
        IFN_TRY(ifn_vision_golden(s, prompt, prompt_count, golden, golden_count));
    }
    /* Real public-logo questions rendered with the pinned official template. */
    logo = malloc(512 * 4800 * sizeof(float));
    IFN_TRY(!logo);
    IFN_TRY(ifn_vision_read(argv[2], "case-12.canonical.f32", logo, 512 * 4800 * sizeof(float),
                            "e892e0deaf6ca0f8ef8f963a5cc4ba914019b04f727ebbed3651ec1d4825bc87"));
    const char *tasks[] = {"name", "hat", "water"};
    for (unsigned task = 0; task < 3; ++task) {
        snprintf(path, sizeof path, "%s/%s.tokens", argv[4], tasks[task]);
        f = fopen(path, "rb");
        IFN_TRY(!f);
        unsigned n = 0, first = 0, count = 0, budget = 0;
        IFN_TRY(ifn_vision_unsigned(f, 4096, &n) || !n || ifn_vision_unsigned(f, 4096, &first) ||
                ifn_vision_unsigned(f, 512, &count) || count != 512 ||
                ifn_vision_unsigned(f, 128, &budget) || !budget);
        for (unsigned i = 0; i < n; ++i) {
            IFN_TRY(ifn_vision_unsigned(f, 200057, &value));
            ids[i] = (int32_t)value;
        }
        IFN_TRY(fclose(f));
        f = NULL;
        ifn_vision_request visual = {encoder, 1, {{logo, 16, 32, 512 * 4800, {first, 512, 0}}}};
        ifn_decode_stats stats = {0};
        uint64_t start = ifn_host_now_ns();
        IFN_TRY(ifn_session_generate_image(s, ids, n, budget, NULL, &visual, output, 128, NULL,
                                           NULL, &stats, NULL));
        uint64_t elapsed = ifn_host_now_ns() - start;
        snprintf(path, sizeof path, "%s/%s.output", argv[5], tasks[task]);
        f = fopen(path, "wbx");
        IFN_TRY(!f);
        fprintf(f, "%u %llu\n", stats.generation.generated_tokens, (unsigned long long)elapsed);
        for (unsigned i = 0; i < stats.generation.generated_tokens; ++i)
            fprintf(f, "%d\n", output[i]);
        IFN_TRY(fclose(f));
        f = NULL;
        IFN_TRY(ifn_vision_golden(s, prompt, prompt_count, golden, golden_count));
    }
    failed = 0;
done:
    ifn_vision_active = NULL;
    if (f)
        fclose(f);
    free(logo);
    free(logits);
    ifn_safetensors_close(file);
    ifn_inkling_checkpoint_close(checkpoint);
    if (ifn_session_destroy(&s))
        failed = 1;
    if (ifn_vision_patch_destroy(&encoder))
        failed = 1;
    if (ifn_gpu_weights_destroy(&weights))
        failed = 1;
    if (failed)
        return 1;
    snprintf(path, sizeof path, "%s/native.json", argv[5]);
    f = fopen(path, "wbx");
    if (!f)
        return 1;
    fprintf(
        f,
        "{\"format_version\":1,\"vision_profile\":\"inkling2-vision-fp32-v1\",\"handoff\":\"bf16-"
        "rne-as-fp32\",\"mode\":%u,\"kv_format\":%u,\"cases\":7,\"teacher_forced\":[40,12,309,17],"
        "\"greedy_heads\":[%d,%d,%d,%d,%d,%d,%d],\"golden_checks\":14,\"cancellation_stages\":3,"
        "\"semantic_tasks\":3,\"cleanup\":true}\n",
        mode, kv, ifn_vision_heads[0], ifn_vision_heads[1], ifn_vision_heads[2],
        ifn_vision_heads[3], ifn_vision_heads[4], ifn_vision_heads[5], ifn_vision_heads[6]);
    return fclose(f) != 0;
}
