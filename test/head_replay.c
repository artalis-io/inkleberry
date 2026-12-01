/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Diagnostic only: replay existing heads over immutable post-normalization
 * states. No forward pass occurs in replay mode; production code is unchanged. */
#include "engine_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_HEAD_PROMPT_LIMIT 16384u

typedef struct {
    ifn_ar_model model;
    ifn_session *session;
    void *stream, *device_norm, *device_position, *buffers[4];
    unsigned width, prompt_count, calls, failed;
    int32_t position, token;
    float norm[8 * IFN_INKLING_HIDDEN], saved_norm[8 * IFN_INKLING_HIDDEN];
    float logits[IFN_INKLING_VOCAB], saved_logits[IFN_INKLING_VOCAB];
    int32_t prompt[IFN_HEAD_PROMPT_LIMIT];
} ifn_head_context;

static int ifn_head_file(const char *root, const char *name, void *data, size_t bytes, int write) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", root, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, write ? "wbx" : "rb");
    if (!f)
        return 1;
    int failed;
    if (write)
        failed = fwrite(data, 1, bytes, f) != bytes;
    else
        failed = fread(data, 1, bytes, f) != bytes || fgetc(f) != EOF || ferror(f);
    return fclose(f) || failed;
}

static int ifn_head_norm(const char *directory, ifn_head_context *c) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/norm.f32", directory);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    size_t bytes = fread(c->norm, 1, sizeof c->norm, f);
    size_t count = bytes / sizeof(float);
    int failed = bytes % sizeof(float) || !count || count % IFN_INKLING_HIDDEN || fgetc(f) != EOF ||
                 ferror(f);
    if (fclose(f))
        failed = 1;
    if (failed)
        return 1;
    c->width = (unsigned)(count / IFN_INKLING_HIDDEN);
    for (size_t i = 0; i < count; i++)
        if (!isfinite(c->norm[i]))
            return 1;
    return ifn_head_file(directory, "position.i32", &c->position, sizeof c->position, 0) ||
           c->position < 0 || c->position >= 65536;
}

static int ifn_head_run(ifn_head_context *c) {
    if (ifn_cuda_memcpy_h2d(c->device_norm, c->norm,
                            (size_t)c->width * IFN_INKLING_HIDDEN * sizeof(float)) ||
        ifn_cuda_memcpy_h2d(c->device_position, &c->position, sizeof c->position))
        return 1;
    ifn_launch_lm_head_argmax(&c->model.unembed, c->device_norm, c->buffers[0], c->buffers[1],
                              c->buffers[2], c->buffers[3], NULL, c->device_position, NULL, NULL,
                              NULL, NULL, NULL, 0, (int32_t)c->width, c->stream);
    if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(c->stream) ||
        ifn_cuda_memcpy_d2h(
            c->logits, (const float *)c->buffers[1] + (size_t)(c->width - 1) * IFN_INKLING_VOCAB,
            sizeof c->logits))
        return 1;
    for (unsigned i = 0; i < IFN_INKLING_VOCAB; i++)
        if (!isfinite(c->logits[i]))
            return 1;
    return 0;
}

static int ifn_head_token(void *pointer, int32_t token) {
    ifn_head_context *c = pointer;
    c->calls++;
    c->token = token;
    c->width = (c->prompt_count - 1) % 8 + 1;
    if (c->calls != 1 || ifn_cuda_stream_sync(c->session->stream) ||
        ifn_cuda_memcpy_d2h(c->norm, c->session->mlp_normed,
                            (size_t)c->width * IFN_INKLING_HIDDEN * sizeof(float)) ||
        ifn_cuda_memcpy_d2h(&c->position, c->session->d_pos, sizeof c->position) ||
        ifn_head_run(c)) {
        c->failed = 1;
        return 0;
    }
    float maximum = c->logits[0];
    for (unsigned i = 1; i < IFN_INKLING_VOCAB; i++)
        if (c->logits[i] > maximum)
            maximum = c->logits[i];
    if (token < 0 || token >= IFN_INKLING_VOCAB || c->logits[token] != maximum)
        c->failed = 1;
    return !c->failed;
}

int main(int argc, char **argv) {
    if ((argc != 6 && argc != 7) || strlen(argv[1]) > 1700 || strlen(argv[4]) > 1700 ||
        strlen(argv[5]) > 1700)
        return 2;
    int capture = !strcmp(argv[3], "capture");
    if ((!capture && strcmp(argv[3], "replay")) || argc != (capture ? 7 : 6))
        return 2;
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    if (!strcmp(argv[2], "nvfp4"))
        wc.mode = IFN_WEIGHT_NVFP4;
    else if (!strcmp(argv[2], "fp8"))
        wc.mode = IFN_WEIGHT_FP8;
    else if (!strcmp(argv[2], "exact"))
        wc.mode = IFN_WEIGHT_EXACT;
    else
        return 2;
    wc.with_mtp = 0;
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = 65536;
    sc.use_graphs = 1;
    if (capture) {
        if (!strcmp(argv[6], "bf16"))
            sc.kv_format = IFN_KV_BF16;
        else if (!strcmp(argv[6], "fp8"))
            sc.kv_format = IFN_KV_FP8;
        else
            return 2;
    }
    int failed = 0, entered = 0;
    ifn_device_scope scope;
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_head_context *c = calloc(1, sizeof *c);
    char path[2048];
#define IFN_HEAD_TRY(x)                                                                            \
    do {                                                                                           \
        if ((x)) {                                                                                 \
            fprintf(stderr, "head replay check %d failed\n", __LINE__);                            \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_HEAD_TRY(!c);
    IFN_HEAD_TRY(ifn_cuda_enter(0, &scope));
    entered = 1;
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    IFN_HEAD_TRY(ifn_inkling_checkpoint_open(path, NULL, NULL, &checkpoint));
    IFN_HEAD_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_HEAD_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_inkling_checkpoint_close(checkpoint);
    checkpoint = NULL;
    IFN_HEAD_TRY(ifn_ar_bind(weights, &c->model));
    IFN_HEAD_TRY(c->model.unembed.kind != wc.mode || c->model.unembed.rows != IFN_INKLING_VOCAB ||
                 c->model.unembed.cols != IFN_INKLING_HIDDEN);
    IFN_HEAD_TRY(ifn_cuda_stream_create(&c->stream));
    IFN_HEAD_TRY(ifn_cuda_malloc(&c->device_norm, sizeof c->norm));
    IFN_HEAD_TRY(ifn_cuda_malloc(&c->device_position, sizeof c->position));
    const size_t sizes[] = {8 * sizeof(float), 8 * IFN_INKLING_VOCAB * sizeof(float),
                            8 * 1024 * sizeof(float), 8 * 1024 * sizeof(float)};
    for (unsigned i = 0; i < 4; i++)
        IFN_HEAD_TRY(ifn_cuda_malloc(&c->buffers[i], sizes[i]));
    if (capture) {
        FILE *input = fopen(argv[4], "rb");
        IFN_HEAD_TRY(!input);
        size_t bytes = fread(c->prompt, 1, sizeof c->prompt, input);
        int invalid = !bytes || bytes % 4 || fgetc(input) != EOF || ferror(input);
        if (fclose(input))
            invalid = 1;
        IFN_HEAD_TRY(invalid);
        c->prompt_count = (unsigned)(bytes / 4);
        for (unsigned i = 0; i < c->prompt_count; i++)
            IFN_HEAD_TRY(c->prompt[i] < 0 || c->prompt[i] >= IFN_INKLING_VOCAB);
        IFN_HEAD_TRY(ifn_session_create(weights, &sc, NULL, &c->session));
        int32_t selected = -1, saved_position = -1;
        for (unsigned run = 0; run < 2; run++) {
            IFN_HEAD_TRY(ifn_session_reset(c->session));
            c->calls = c->failed = 0;
            ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
            ifn_decode_stats stats;
            int32_t output;
            IFN_HEAD_TRY(ifn_session_generate_ex(c->session, c->prompt, c->prompt_count, 1,
                                                 &options, &output, 1, ifn_head_token, c, &stats));
            IFN_HEAD_TRY(c->failed || c->calls != 1 || stats.generation.generated_tokens != 1 ||
                         stats.generation.finish_reason != IFN_FINISH_LENGTH || output != c->token);
            if (!run) {
                memcpy(c->saved_logits, c->logits, sizeof c->logits);
                memcpy(c->saved_norm, c->norm, sizeof c->norm);
                selected = c->token;
                saved_position = c->position;
            } else
                IFN_HEAD_TRY(selected != c->token || saved_position != c->position ||
                             memcmp(c->saved_logits, c->logits, sizeof c->logits) ||
                             memcmp(c->saved_norm, c->norm, sizeof c->norm));
        }
        IFN_HEAD_TRY(ifn_head_file(argv[5], "norm.f32", c->norm,
                                   (size_t)c->width * IFN_INKLING_HIDDEN * sizeof(float), 1));
        IFN_HEAD_TRY(ifn_head_file(argv[5], "position.i32", &c->position, sizeof c->position, 1));
        IFN_HEAD_TRY(ifn_head_file(argv[5], "own.logits.f32", c->logits, sizeof c->logits, 1));
        printf("{\"kind\":\"head-state\",\"mode\":%u,\"kv\":%u,\"prompt_tokens\":%u,\"position\":%"
               "d,\"width\":%u,\"selected\":%d,\"repetitions\":2}\n",
               wc.mode, sc.kv_format, c->prompt_count, c->position, c->width, selected);
    } else {
        for (unsigned i = 0; i < 4; i++) {
            char state[2048], name[64];
            int n = snprintf(state, sizeof state, "%s/state-%u", argv[4], i);
            IFN_HEAD_TRY(n < 0 || (size_t)n >= sizeof state || ifn_head_norm(state, c));
            IFN_HEAD_TRY(ifn_head_run(c));
            memcpy(c->saved_logits, c->logits, sizeof c->logits);
            IFN_HEAD_TRY(ifn_head_run(c));
            IFN_HEAD_TRY(memcmp(c->saved_logits, c->logits, sizeof c->logits));
            snprintf(name, sizeof name, "state-%u.logits.f32", i);
            IFN_HEAD_TRY(ifn_head_file(argv[5], name, c->logits, sizeof c->logits, 1));
            printf("{\"kind\":\"head-replay\",\"head_mode\":%u,\"state\":%u,\"width\":%u,"
                   "\"position\":%d,\"repetitions\":2}\n",
                   wc.mode, i, c->width, c->position);
        }
    }
    fflush(stdout);
done:
    if (failed)
        fprintf(stderr, "head replay failed: %s\n", ifn_last_error());
    if (c && c->session && ifn_session_destroy(&c->session))
        failed = 1;
    if (c) {
        for (unsigned i = 0; i < 4; i++)
            if (c->buffers[i] && ifn_cuda_free(c->buffers[i]))
                failed = 1;
        if (c->device_position && ifn_cuda_free(c->device_position))
            failed = 1;
        if (c->device_norm && ifn_cuda_free(c->device_norm))
            failed = 1;
        if (c->stream && ifn_cuda_stream_destroy(c->stream))
            failed = 1;
    }
    if (ifn_gpu_weights_destroy(&weights))
        failed = 1;
    ifn_inkling_checkpoint_close(checkpoint);
    if (entered && ifn_cuda_leave(&scope))
        failed = 1;
    free(c);
    return failed ? 1 : 0;
}
