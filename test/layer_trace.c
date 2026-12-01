/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Test-only sparse capture through existing IFN_TEST_NUMERICS hooks. */
#include "engine_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "projection_capture.h"

#define IFN_LAYER_LIMIT 16384u
static FILE *ifn_layer_data, *ifn_layer_index;
static unsigned ifn_layer_count, ifn_layer_enabled, ifn_layer_records;
static uint64_t ifn_layer_offset;
static ifn_session *ifn_layer_session;
static float ifn_layer_norm[8 * IFN_INKLING_HIDDEN];
static int32_t ifn_layer_position, ifn_layer_token;
static unsigned ifn_layer_calls;

static int ifn_layer_write(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                           const void *device, size_t width, int integers) {
    unsigned char host[6552 * sizeof(float)];
    for (int32_t b = 0; b < batch; b++) {
        int32_t position = s->position + b;
        if (position != 0 && position != (int32_t)ifn_layer_count - 1 && position % 2048 != 2047)
            continue;
        const void *row = (const unsigned char *)device + (size_t)b * width * 4;
        if (ifn_cuda_memcpy_d2h(host, row, width * 4))
            return 1;
        for (size_t i = 0; i < width; i++) {
            if (integers) {
                int32_t value;
                memcpy(&value, host + i * 4, 4);
                if (value < 0 || value >= IFN_INKLING_EXPERTS)
                    return 1;
            } else {
                float value;
                memcpy(&value, host + i * 4, 4);
                if (!isfinite(value))
                    return 1;
            }
        }
        if (fwrite(host, 4, width, ifn_layer_data) != width ||
            fprintf(ifn_layer_index,
                    "{\"position\":%d,\"visit\":%u,\"stage\":\"%s\",\"width\":%zu,"
                    "\"batch\":%d,\"offset\":%llu,\"dtype\":\"%s\"}\n",
                    position, visit, stage, width, batch, (unsigned long long)ifn_layer_offset,
                    integers ? "i32" : "f32") < 0)
            return 1;
        ifn_layer_offset += width * 4;
        ifn_layer_records++;
    }
    return 0;
}

void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    /* The generation head's ordinary greedy path need not materialize full logits. */
    if (!ifn_layer_enabled || s->status != IFN_OK || !strcmp(stage, "logits"))
        return;
    if (batch < 1 || batch > 2048 || width > 6552 || !width || s->position < 0 ||
        (unsigned)s->position + (unsigned)batch > ifn_layer_count ||
        ifn_cuda_stream_sync(s->stream) ||
        ifn_layer_write(s, batch, visit, stage, data, width, 0)) {
        s->status = IFN_GPU_ERROR;
        return;
    }
    if (ifn_projection_directory && s->position == 0 && visit == 0 && !strcmp(stage, "qrgs") &&
        ifn_projection_capture(s, batch, data)) {
        s->status = IFN_IO;
        return;
    }
    if (!strcmp(stage, "router_weights") &&
        ifn_layer_write(s, batch, visit, "router_ids", batch > 8 ? s->p_route_ids : s->route_ids, 8,
                        1))
        s->status = IFN_GPU_ERROR;
}

static int ifn_layer_token_callback(void *context, int32_t token) {
    (void)context;
    ifn_layer_calls++;
    ifn_layer_token = token;
    size_t width = (ifn_layer_count - 1) % 8 + 1;
    if (ifn_layer_calls != 1 || ifn_cuda_stream_sync(ifn_layer_session->stream) ||
        ifn_cuda_memcpy_d2h(ifn_layer_norm, ifn_layer_session->mlp_normed,
                            width * IFN_INKLING_HIDDEN * sizeof(float)) ||
        ifn_cuda_memcpy_d2h(&ifn_layer_position, ifn_layer_session->d_pos, 4)) {
        ifn_layer_session->status = IFN_GPU_ERROR;
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if ((argc != 6 && argc != 7) || strlen(argv[1]) > 1500 || strlen(argv[5]) > 1500 ||
        (argc == 7 && strcmp(argv[6], "--projection")))
        return 2;
    if (argc == 7)
        ifn_projection_directory = argv[5];
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    if (!strcmp(argv[2], "nvfp4"))
        wc.mode = IFN_WEIGHT_NVFP4;
    else if (!strcmp(argv[2], "exact"))
        wc.mode = IFN_WEIGHT_EXACT;
    else
        return 2;
    wc.with_mtp = 0;
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = 65536;
    sc.use_graphs = 0;
    if (!strcmp(argv[3], "fp8"))
        sc.kv_format = IFN_KV_FP8;
    else if (!strcmp(argv[3], "bf16"))
        sc.kv_format = IFN_KV_BF16;
    else
        return 2;
    int32_t tokens[IFN_LAYER_LIMIT];
    FILE *input = fopen(argv[4], "rb");
    if (!input)
        return 2;
    size_t bytes = fread(tokens, 1, sizeof tokens, input);
    int invalid = bytes % 4 || bytes <= 32 * 4 || fgetc(input) != EOF || ferror(input);
    if (fclose(input))
        invalid = 1;
    if (invalid)
        return 2;
    ifn_layer_count = (unsigned)(bytes / 4);
    for (unsigned i = 0; i < ifn_layer_count; i++)
        if (tokens[i] < 0 || tokens[i] >= IFN_INKLING_VOCAB)
            return 2;
    char path[2048];
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    int failed = 0;
#define IFN_LAYER_TRY(x)                                                                           \
    do {                                                                                           \
        if ((x)) {                                                                                 \
            fprintf(stderr, "layer capture failed at line %d\n", __LINE__);                        \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_LAYER_TRY(ifn_inkling_checkpoint_open(path, NULL, NULL, &checkpoint));
    IFN_LAYER_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_LAYER_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_inkling_checkpoint_close(checkpoint);
    checkpoint = NULL;
    IFN_LAYER_TRY(ifn_session_create(weights, &sc, NULL, &ifn_layer_session));
    float saved[8 * IFN_INKLING_HIDDEN] = {0};
    int32_t saved_position = -1, saved_token = -1;
    for (unsigned run = 0; run < 3; run++) {
        ifn_layer_enabled = run != 0;
        ifn_projection_run = run;
        ifn_projection_calls = 0;
        ifn_layer_records = 0;
        ifn_layer_offset = 0;
        if (ifn_layer_enabled) {
            snprintf(path, sizeof path, "%s/trace-%u.bin", argv[5], run);
            ifn_layer_data = fopen(path, "wbx");
            IFN_LAYER_TRY(!ifn_layer_data);
            snprintf(path, sizeof path, "%s/trace-%u.jsonl", argv[5], run);
            ifn_layer_index = fopen(path, "wbx");
            IFN_LAYER_TRY(!ifn_layer_index);
        }
        IFN_LAYER_TRY(ifn_session_reset(ifn_layer_session));
        ifn_layer_calls = 0;
        ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
        ifn_decode_stats stats;
        int32_t output;
        IFN_LAYER_TRY(ifn_session_generate_ex(ifn_layer_session, tokens, ifn_layer_count, 1,
                                              &options, &output, 1, ifn_layer_token_callback, NULL,
                                              &stats));
        IFN_LAYER_TRY(ifn_layer_calls != 1 || stats.generation.generated_tokens != 1 ||
                      stats.generation.finish_reason != IFN_FINISH_LENGTH ||
                      output != ifn_layer_token);
        if (!run) {
            memcpy(saved, ifn_layer_norm, sizeof saved);
            saved_position = ifn_layer_position;
            saved_token = output;
        } else {
            IFN_LAYER_TRY(memcmp(saved, ifn_layer_norm, sizeof saved) ||
                          saved_position != ifn_layer_position || saved_token != output);
            int error = fclose(ifn_layer_data);
            ifn_layer_data = NULL;
            if (fclose(ifn_layer_index))
                error = 1;
            ifn_layer_index = NULL;
            IFN_LAYER_TRY(error || !ifn_layer_records ||
                          (ifn_projection_directory && ifn_projection_calls != 1));
        }
    }
    snprintf(path, sizeof path, "%s/norm.f32", argv[5]);
    FILE *norm = fopen(path, "wbx");
    IFN_LAYER_TRY(!norm);
    size_t width = (ifn_layer_count - 1) % 8 + 1;
    int error = fwrite(saved, 4, width * IFN_INKLING_HIDDEN, norm) != width * IFN_INKLING_HIDDEN;
    if (fclose(norm))
        error = 1;
    IFN_LAYER_TRY(error);
    printf("{\"kind\":\"layer-state\",\"weight_mode\":%u,\"kv_format\":%u,\"graphs\":false,"
           "\"runs\":3,\"traced_runs\":2,\"prompt_tokens\":%u,\"position\":%d,\"selected\":%d,"
           "\"records\":%u,\"observer_preserved_state\":true}\n",
           wc.mode, sc.kv_format, ifn_layer_count, saved_position, saved_token, ifn_layer_records);
    IFN_LAYER_TRY(fflush(stdout));
done:
    if (ifn_layer_data && fclose(ifn_layer_data))
        failed = 1;
    if (ifn_layer_index && fclose(ifn_layer_index))
        failed = 1;
    if (ifn_session_destroy(&ifn_layer_session))
        failed = 1;
    if (ifn_gpu_weights_destroy(&weights))
        failed = 1;
    ifn_inkling_checkpoint_close(checkpoint);
    return failed;
}
