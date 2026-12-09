/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Reserved-GPU diagnostic only. Uses existing numerical taps, never production
 * embedding overrides. MODEL FEATURES GOLDEN OUTPUT; OUTPUT must exist empty.
 * GOLDEN: mode kv prompt_count output_count, then prompt IDs then expected IDs.
 * All integers decimal, greedy seed 42, no graphs/speculation/MTP/lookup. */
#include "engine_internal.h"
#include "sha256.h"
#include "vision_override.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include "projection_capture.h"

#define IFN_VISION_PROMPT 2065u
static ifn_vision_test_attachment *ifn_vision_active;
static const char *ifn_vision_directory;
static unsigned ifn_vision_case;
static int ifn_vision_controls;

static int ifn_vision_write(const char *stage, unsigned position, const void *data, size_t size) {
    char path[2048];
    int n = snprintf(path, sizeof(path), "%s/case-%u-p%u-%s.f32", ifn_vision_directory,
                     ifn_vision_case, position, stage);
    if (n < 0 || (size_t)n >= sizeof(path))
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int failed = fwrite(data, 1, size, f) != size;
    return fclose(f) || failed;
}

static int ifn_vision_selected(unsigned position) {
    return position == 0 || (position >= 2046 && position <= 2051) || position >= 2060;
}

void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    if (!ifn_vision_active || s->status != IFN_OK)
        return;
    int embedding = !strcmp(stage, "embedding");
    int first_layer = ifn_vision_controls && visit == 0 &&
                      (!strcmp(stage, "attention_input") || !strcmp(stage, "key_projection"));
    int projection =
        ifn_vision_controls && visit == 0 && s->position == 0 && !strcmp(stage, "qrgs");
    if (!embedding && !(visit == 48 && !strcmp(stage, "final_norm")) && !first_layer && !projection)
        return;
    size_t expected_width = projection ? 6552 : !strcmp(stage, "key_projection") ? 1024 : 2304;
    if (batch < 1 || batch > 2048 || width != expected_width || s->position < 0 ||
        ifn_cuda_stream_sync(s->stream)) {
        s->status = IFN_GPU_ERROR;
        return;
    }
    if (projection) {
        if (ifn_projection_capture(s, batch, data))
            s->status = IFN_IO;
        return;
    }
    if (embedding && ifn_vision_case < 2) {
        ifn_status status =
            ifn_vision_test_inject(ifn_vision_active, (size_t)s->position, (size_t)batch,
                                   (float *)data, ifn_cuda_memcpy_h2d);
        if (status != IFN_OK) {
            s->status = status;
            return;
        }
    }
    float host[2304];
    for (int32_t row = 0; row < batch; ++row) {
        unsigned position = (unsigned)(s->position + row);
        if (!ifn_vision_selected(position))
            continue;
        if (ifn_cuda_memcpy_d2h(host, data + (size_t)row * width, width * sizeof(float))) {
            s->status = IFN_GPU_ERROR;
            return;
        }
        for (size_t i = 0; i < width; ++i)
            if (!isfinite(host[i])) {
                s->status = IFN_FORMAT;
                return;
            }
        if (embedding && ifn_vision_case < 2 && position >= ifn_vision_active->span.first &&
            position < ifn_vision_active->span.first + 4 &&
            memcmp(host,
                   ifn_vision_active->features + (position - ifn_vision_active->span.first) * 2304,
                   sizeof(host))) {
            s->status = IFN_FORMAT;
            return;
        }
        if (ifn_vision_write(stage, position, host, width * sizeof(float))) {
            s->status = IFN_IO;
            return;
        }
    }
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

static int ifn_vision_features(const char *path, ifn_vision_test_attachment *a) {
    unsigned char bytes[4 * 2304 * 2], sum[32];
    char hex[65];
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    int bad = fread(bytes, 1, sizeof(bytes), f) != sizeof(bytes) || fgetc(f) != EOF || ferror(f);
    if (fclose(f))
        bad = 1;
    if (bad || !ifn_sha256_hash(bytes, sizeof(bytes), sum))
        return 1;
    ifn_sha256_hex(sum, hex);
    if (strcmp(hex, "ca518530799c9cdcc64724296aa862b74748367779a81ff899fbbefdf34bf3ea"))
        return 1;
    for (size_t i = 0; i < 4 * 2304; ++i) {
        uint32_t bits = ((uint32_t)bytes[2 * i] | (uint32_t)bytes[2 * i + 1] << 8) << 16;
        memcpy(a->features + i, &bits, 4);
        if (!isfinite(a->features[i]))
            return 1;
    }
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

int main(int argc, char **argv) {
    if ((argc != 5 && argc != 6) || (argc == 6 && strcmp(argv[5], "--controls")) ||
        strlen(argv[1]) > 1500 || strlen(argv[4]) > 1500)
        return 2;
    ifn_vision_directory = argv[4];
    ifn_vision_controls = argc == 6;
    ifn_projection_directory = ifn_vision_controls ? argv[4] : NULL;
    ifn_vision_test_attachment attachment = {0};
    if (ifn_vision_features(argv[2], &attachment))
        return 2;
    unsigned mode = 0, kv = 0, prompt_count = 0, golden_count = 0, value = 0;
    int32_t prompt[4096], golden[64];
    FILE *f = fopen(argv[3], "rb");
    if (!f)
        return 2;
    int invalid = ifn_vision_unsigned(f, 2, &mode) || (mode != 0 && mode != 2) ||
                  ifn_vision_unsigned(f, 1, &kv) || ifn_vision_unsigned(f, 4096, &prompt_count) ||
                  !prompt_count || ifn_vision_unsigned(f, 64, &golden_count) || !golden_count;
    for (unsigned i = 0; !invalid && i < prompt_count + golden_count; ++i) {
        invalid = ifn_vision_unsigned(f, 200057, &value) || value == IFN_VISION_PLACEHOLDER;
        if (!invalid) {
            if (i < prompt_count)
                prompt[i] = (int32_t)value;
            else
                golden[i - prompt_count] = (int32_t)value;
        }
    }
    if (!invalid) {
        int ch;
        while ((ch = fgetc(f)) != EOF)
            if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r')
                invalid = 1;
        if (ferror(f))
            invalid = 1;
    }
    if (fclose(f))
        invalid = 1;
    if (invalid)
        return 2;
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *s = NULL;
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    wc.mode = mode;
    wc.with_mtp = 0;
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = 8192;
    sc.use_graphs = 0;
    sc.kv_format = kv;
    char path[2048];
    snprintf(path, sizeof(path), "%s/model-00001-of-00001.safetensors", argv[1]);
    int failed = 1;
#define IFN_TRY(call)                                                                              \
    do {                                                                                           \
        if ((call)) {                                                                              \
            fprintf(stderr, "vision handoff failed at %d: %s\n", __LINE__, ifn_last_error());      \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_TRY(ifn_inkling_checkpoint_open(path, NULL, NULL, &checkpoint));
    IFN_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_inkling_checkpoint_close(checkpoint);
    checkpoint = NULL;
    IFN_TRY(ifn_session_create(weights, &sc, NULL, &s));
    IFN_TRY(ifn_vision_golden(s, prompt, prompt_count, golden, golden_count));
    for (ifn_vision_case = 0; ifn_vision_case < (ifn_vision_controls ? 3u : 2u);
         ++ifn_vision_case) {
        int32_t ids[IFN_VISION_PROMPT];
        for (unsigned i = 0; i < IFN_VISION_PROMPT; ++i)
            ids[i] = 40;
        attachment.span = (ifn_vision_span){ifn_vision_case ? 2061 : 2047, 4, 0};
        attachment.injected = 0;
        attachment.paths = 0;
        ifn_projection_run = ifn_vision_case;
        ifn_projection_calls = 0;
        if (ifn_vision_case < 2)
            for (size_t i = 0; i < 4; ++i)
                ids[attachment.span.first + i] = IFN_VISION_PLACEHOLDER;
        size_t image_tokens = 4;
        IFN_TRY(ifn_vision_validate_spans(
            ids, IFN_VISION_PROMPT, ifn_vision_case < 2 ? &attachment.span : NULL,
            ifn_vision_case < 2 ? 1 : 0, ifn_vision_case < 2 ? &image_tokens : NULL,
            ifn_vision_case < 2 ? 1 : 0));
        IFN_TRY(ifn_session_reset(s));
        ifn_vision_active = &attachment;
        int32_t token;
        ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
        options.seed = 42;
        ifn_decode_stats stats = {0};
        IFN_TRY(ifn_session_generate_ex(s, ids, IFN_VISION_PROMPT, 1, &options, &token, 1, NULL,
                                        NULL, &stats));
        IFN_TRY(s->position != (int32_t)IFN_VISION_PROMPT);
        IFN_TRY(ifn_vision_case < 2
                    ? (attachment.injected != 4 || attachment.paths != (ifn_vision_case ? 6u : 3u))
                    : (attachment.injected != 0 || attachment.paths != 0));
        IFN_TRY(ifn_vision_controls && ifn_projection_calls != 1);
        float *logits = malloc(IFN_INKLING_VOCAB * sizeof(float));
        if (!logits)
            goto done;
        const int32_t forced[] = {40, 12, 309, 17};
        for (unsigned i = 0; i < 4; ++i) {
            int error = ifn_session_logits(s, forced + i, 1, 0, logits, IFN_INKLING_VOCAB);
            for (unsigned k = 0; !error && k < IFN_INKLING_VOCAB; ++k)
                if (!isfinite(logits[k]))
                    error = 1;
            if (!error)
                error = ifn_vision_write("logits", IFN_VISION_PROMPT + i, logits,
                                         IFN_INKLING_VOCAB * sizeof(float));
            if (s->position != (int32_t)(IFN_VISION_PROMPT + i + 1))
                error = 1;
            if (error) {
                free(logits);
                goto done;
            }
        }
        free(logits);
        /* Retire only this test attachment. No device repair; normal public reset. */
        ifn_vision_active = NULL;
        IFN_TRY(ifn_vision_golden(s, prompt, prompt_count, golden, golden_count));
    }
    failed = 0;
done:
    ifn_vision_active = NULL;
    ifn_inkling_checkpoint_close(checkpoint);
    if (ifn_session_destroy(&s))
        failed = 1;
    if (ifn_gpu_weights_destroy(&weights))
        failed = 1;
    if (failed)
        return 1;
    snprintf(path, sizeof(path), "%s/native.json.tmp", argv[4]);
    f = fopen(path, "wbx");
    if (!f)
        return 1;
    int written =
        fprintf(f,
                "{\"format_version\":%u,\"mode\":%u,\"kv_format\":%u,\"graphs\":false,"
                "\"mtp\":false,\"seed\":42,\"prompt_tokens\":2065,\"spans\":[2047,2061],"
                "\"teacher_forced\":[40,12,309,17],\"golden_checks\":%u,\"text_control\":%s,"
                "\"first_layer_trace\":%s,\"native_checks_"
                "passed\":true,\"reference_comparison\":\"PENDING\"}\n",
                ifn_vision_controls ? 2u : 1u, mode, kv, ifn_vision_controls ? 4u : 3u,
                ifn_vision_controls ? "true" : "false", ifn_vision_controls ? "true" : "false");
    int closed = fclose(f);
    if (written < 0 || closed)
        return 1;
    char final_path[2048];
    snprintf(final_path, sizeof(final_path), "%s/native.json", argv[4]);
    return rename(path, final_path) != 0;
}
