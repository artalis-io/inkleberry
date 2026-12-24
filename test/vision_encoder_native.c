/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mini_vision.h"
#include "engine_vision_encoder.h"
#include "vision_input.h"
#include "host_clock.h"
#include "sha256.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "encoder:%d: %s (%s)\n", __LINE__, #x, ifn_last_error());              \
            goto fail;                                                                             \
        }                                                                                          \
    } while (0)

static const unsigned ifn_vision_encoder_cases[][3] = {
    {1, 1, 3},       {40, 40, 3},     {41, 41, 3},   {41, 39, 4},   {9, 9, 4},
    {81, 41, 4},     {641, 41, 3},    {41, 641, 4},  {320, 320, 3}, {640, 640, 3},
    {1280, 1280, 3}, {2560, 1280, 3}, {1280, 640, 3}};

typedef struct {
    char name[128], hash[65];
} ifn_vision_test_weight;

typedef struct {
    const ifn_safetensors *file;
    ifn_vision_test_weight items[IFN_VISION_TENSORS];
    size_t count;
} ifn_vision_test_weights;

typedef struct {
    unsigned case_index, captures;
    size_t tokens, positions, element_bytes, width;
    const char *folder;
    char hashes[28][65], input_hash[65], feature_hash[65];
    uint64_t elapsed[5];
    bool passed;
} ifn_vision_test_case;

static int ifn_vision_encoder_io(const char *folder, const char *name, void *data, size_t bytes,
                                 bool write) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", folder, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 0;
    FILE *f = fopen(path, write ? "wbx" : "rb");
    if (!f)
        return 0;
    int ok = write ? fwrite(data, 1, bytes, f) == bytes
                   : fread(data, 1, bytes, f) == bytes && fgetc(f) == EOF;
    if (fclose(f))
        ok = 0;
    return ok;
}

static bool ifn_vision_encoder_hash(const void *data, size_t bytes, char out[65]) {
    unsigned char digest[32];
    if (!ifn_sha256_hash(data, bytes, digest))
        return false;
    ifn_sha256_hex(digest, out);
    return true;
}

static ifn_status ifn_vision_encoder_weight(void *context, const ifn_inkling_spec *spec) {
    ifn_vision_test_weights *w = context;
    if (w->count >= IFN_VISION_TENSORS)
        return IFN_LIMIT;
    const void *data = NULL;
    size_t bytes = 0;
    ifn_status status = ifn_safetensors_named_data(w->file, spec->name, &data, &bytes);
    if (status != IFN_OK)
        return status;
    ifn_vision_test_weight *item = &w->items[w->count++];
    int n = snprintf(item->name, sizeof item->name, "%s", spec->name);
    if (n < 0 || (size_t)n >= sizeof item->name ||
        !ifn_vision_encoder_hash(data, bytes, item->hash))
        return IFN_LIMIT;
    return IFN_OK;
}

static ifn_status ifn_vision_encoder_trace_write(void *context, unsigned boundary, const void *data,
                                                 size_t bytes) {
    ifn_vision_test_case *c = context;
    size_t expected = boundary <= 23
                          ? c->positions * 1024 * c->element_bytes
                          : c->tokens * (boundary == 27 ? c->width : 4096) * c->element_bytes;
    if (boundary != c->captures || boundary >= 28 || bytes != expected)
        return IFN_FORMAT;
    char name[96];
    int n = snprintf(name, sizeof name, "case-%02u-stage-%02u.%s", c->case_index, boundary,
                     c->element_bytes == 4 ? "f32" : "bf16");
    if (n < 0 || (size_t)n >= sizeof name ||
        !ifn_vision_encoder_io(c->folder, name, (void *)data, bytes, true) ||
        !ifn_vision_encoder_hash(data, bytes, c->hashes[boundary]))
        return IFN_IO;
    ++c->captures;
    return IFN_OK;
}

static ifn_status ifn_vision_encoder_arm_cancel(void *context, unsigned boundary, const void *data,
                                                size_t bytes) {
    (void)data;
    (void)bytes;
    if (boundary == 11)
        *(bool *)context = true;
    return IFN_OK;
}

static bool ifn_vision_encoder_cancel(void *context) {
    return *(bool *)context;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 7)
        return 2;
    bool memory_only = false, fp32 = false;
    bool small = argc == 5 && !strcmp(argv[4], "--small");
    const size_t limit = small ? IFN_VISION_SMALL_MAX_CELLS : 2048;
    const ifn_vision_geometry geometry = {small ? IFN_VISION_SMALL_WIDTH : IFN_INKLING_HIDDEN};
    unsigned selected = 0;
    for (int i = 4; i < argc; ++i) {
        if (small) {
            fp32 = true;
        } else if (!strcmp(argv[i], "--fp32") && !fp32) {
            fp32 = true;
        } else if (!strcmp(argv[i], "--memory-only") && !memory_only && i + 1 < argc) {
            char *end = NULL;
            const char *text = argv[++i];
            unsigned long value = strtoul(text, &end, 10);
            if (!*text || *end || value >= 13)
                return 2;
            selected = (unsigned)value;
            memory_only = true;
        } else
            return 2;
    }
    size_t element_bytes = fp32 ? sizeof(float) : 2;
    ifn_safetensors *file = NULL;
    ifn_vision_patch_owner *owner = NULL;
    ifn_vision_test_weights *weights = calloc(1, sizeof *weights);
    ifn_vision_test_case cases[13] = {0};
    unsigned char *pixels = NULL;
    float *canonical = NULL, *cpu_canonical = NULL;
    void *features = NULL;
    FILE *receipt = NULL;
    IFN_CHECK(weights);
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    weights->file = file;
    IFN_CHECK(ifn_vision_visit_specs(geometry, ifn_vision_encoder_weight, weights) == IFN_OK &&
              weights->count == 422);
    ifn_vision_patch_backend backend =
        fp32 ? ifn_vision_fp32_cuda_backend() : ifn_vision_patch_cuda_backend();
    IFN_CHECK(ifn_vision_patch_create_geometry(geometry, limit, 0, NULL, &backend,
                                               fp32 ? IFN_VISION_FP32 : IFN_VISION_BF16,
                                               &owner) == IFN_OK);
    IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
    IFN_CHECK(ifn_vision_encoder_prepare(owner, file, 64) == IFN_OK);
    ifn_safetensors_close(file);
    file = NULL;
    weights->file = NULL;
    for (unsigned k = 0; k < 13; ++k) {
        if ((memory_only && k != selected) || (small && k >= 6 && k != 12))
            continue;
        ifn_vision_test_case *test = &cases[k];
        test->case_index = k;
        test->width = geometry.width;
        test->element_bytes = element_bytes;
        test->folder = argv[3];
        unsigned w = ifn_vision_encoder_cases[k][0], h = ifn_vision_encoder_cases[k][1],
                 channels = ifn_vision_encoder_cases[k][2];
        size_t stride = w * channels + 7, input_bytes = h * stride - (small ? 7 : 0);
        pixels = malloc(input_bytes);
        IFN_CHECK(pixels);
        char name[96], stem[64];
        if (!small)
            (void)snprintf(stem, sizeof stem, "case-%02u", k);
        else if (k == 12)
            (void)snprintf(stem, sizeof stem, "logo");
        else
            (void)snprintf(stem, sizeof stem, "%ux%u-c%u", w, h, channels);
        (void)snprintf(name, sizeof name, "%s.pixels", stem);
        IFN_CHECK(ifn_vision_encoder_io(argv[2], name, pixels, input_bytes, false));
        IFN_CHECK(ifn_vision_encoder_hash(pixels, input_bytes, test->input_hash));
        ifn_vision_pixels input = {pixels, input_bytes, w, h, stride, channels};
        ifn_vision_plan plan;
        IFN_CHECK(ifn_vision_plan_pixels(&input, limit, &plan) == IFN_OK);
        test->tokens = plan.tokens;
        test->positions = plan.positions;
        canonical = malloc(plan.pixel_bytes);
        cpu_canonical = malloc(plan.pixel_bytes);
        size_t feature_bytes;
        IFN_CHECK(ifn_vision_feature_bytes(geometry, plan.tokens, element_bytes, &feature_bytes));
        features = malloc(feature_bytes);
        IFN_CHECK(canonical && cpu_canonical && features);
        IFN_CHECK(ifn_vision_preprocess(&input, limit, canonical, plan.floats) == IFN_OK);
        (void)snprintf(name, sizeof name, "%s.canonical.f32", stem);
        IFN_CHECK(ifn_vision_encoder_io(argv[2], name, cpu_canonical, plan.pixel_bytes, false) &&
                  !memcmp(canonical, cpu_canonical, plan.pixel_bytes));
        free(cpu_canonical);
        cpu_canonical = NULL;
        IFN_CHECK(ifn_vision_encoder_run(owner, plan.rows, plan.cols, canonical, plan.floats, NULL,
                                         NULL, ifn_vision_encoder_trace_write, test) == IFN_OK &&
                  test->captures == 28);
        IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) == IFN_OK);
        IFN_CHECK(ifn_vision_encoder_hash(features, feature_bytes, test->feature_hash) &&
                  !strcmp(test->feature_hash, test->hashes[27]));
        if (!memory_only) {
            /* Trace run is the warmup; timed runs perform neither trace nor D2H. */
            for (unsigned repetition = 0; repetition < 5; ++repetition) {
                uint64_t start = ifn_host_now_ns();
                IFN_CHECK(start);
                IFN_CHECK(ifn_vision_encoder_run(owner, plan.rows, plan.cols, canonical,
                                                 plan.floats, NULL, NULL, NULL, NULL) == IFN_OK);
                uint64_t end = ifn_host_now_ns();
                IFN_CHECK(end >= start);
                test->elapsed[repetition] = end - start;
                IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) == IFN_OK);
                char hash[65];
                IFN_CHECK(ifn_vision_encoder_hash(features, feature_bytes, hash) &&
                          !strcmp(hash, test->feature_hash));
            }
            bool cancel = false;
            IFN_CHECK(ifn_vision_encoder_run(owner, plan.rows, plan.cols, canonical, plan.floats,
                                             ifn_vision_encoder_cancel, &cancel,
                                             ifn_vision_encoder_arm_cancel,
                                             &cancel) == IFN_CANCELLED &&
                      cancel);
            IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) ==
                      IFN_INVALID_ARGUMENT);
            float alternate[4800] = {0};
            IFN_CHECK(ifn_vision_encoder_run(owner, 1, 1, alternate, 4800, NULL, NULL, NULL,
                                             NULL) == IFN_OK);
            IFN_CHECK(ifn_vision_encoder_run(owner, plan.rows, plan.cols, canonical, plan.floats,
                                             NULL, NULL, NULL, NULL) == IFN_OK);
            IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) == IFN_OK);
            char hash[65];
            IFN_CHECK(ifn_vision_encoder_hash(features, feature_bytes, hash) &&
                      !strcmp(hash, test->feature_hash));
        }
        test->passed = true;
        free(pixels);
        pixels = NULL;
        free(canonical);
        canonical = NULL;
        free(features);
        features = NULL;
        printf("native encoder lifecycle case %u: %zu tokens passed; parity checked separately\n",
               k, test->tokens);
        fflush(stdout);
    }
    IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner);
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/native.json", argv[3]);
    IFN_CHECK(n > 0 && (size_t)n < sizeof path);
    receipt = fopen(path, "wbx");
    IFN_CHECK(receipt);
    IFN_CHECK(fprintf(receipt,
                      "{\"format_version\":1,\"profile\":\"%s\",\"mode\":\"%"
                      "s\",\"tile\":64,\"cleanup\":true,\"weight_sha256\":{",
                      small  ? "small-vision-native-fp32-v1"
                      : fp32 ? "inkling2-vision-fp32-v1"
                             : "inkling2-vision-bf16-v1",
                      memory_only ? "memory-only" : "complete-encoder") > 0);
    for (size_t i = 0; i < weights->count; ++i)
        IFN_CHECK(fprintf(receipt, "%s\"%s\":\"%s\"", i ? "," : "", weights->items[i].name,
                          weights->items[i].hash) > 0);
    IFN_CHECK(fprintf(receipt, "},\"cases\":[") > 0);
    unsigned emitted = 0;
    for (unsigned k = 0; k < 13; ++k) {
        if (!cases[k].passed)
            continue;
        ifn_vision_test_case *test = &cases[k];
        IFN_CHECK(fprintf(receipt,
                          "%s{\"index\":%u,\"tokens\":%zu,\"positions\":%zu,\"input_sha256\":\"%"
                          "s\",\"feature_sha256\":\"%s\",\"canonical_exact\":true,\"repeat_exact\":"
                          "%s,\"cancel_recovery\":%s,\"shape_recovery\":%s,\"elapsed_ns\":[",
                          emitted++ ? "," : "", k, test->tokens, test->positions, test->input_hash,
                          test->feature_hash, memory_only ? "false" : "true",
                          memory_only ? "false" : "true", memory_only ? "false" : "true") > 0);
        for (unsigned i = 0; i < (memory_only ? 0u : 5u); ++i)
            IFN_CHECK(
                fprintf(receipt, "%s%llu", i ? "," : "", (unsigned long long)test->elapsed[i]) > 0);
        IFN_CHECK(fprintf(receipt, "],\"captures\":[") > 0);
        for (unsigned i = 0; i < 28; ++i)
            IFN_CHECK(fprintf(receipt, "%s\"%s\"", i ? "," : "", test->hashes[i]) > 0);
        IFN_CHECK(fprintf(receipt, "]}") > 0);
    }
    IFN_CHECK(fprintf(receipt, "]}\n") > 0);
    int close_status = fclose(receipt);
    receipt = NULL;
    IFN_CHECK(!close_status);
    free(weights);
    return 0;
fail:
    if (receipt)
        fclose(receipt);
    free(weights);
    free(pixels);
    free(canonical);
    free(cpu_canonical);
    free(features);
    ifn_safetensors_close(file);
    if (ifn_vision_patch_destroy(&owner) != IFN_OK)
        fprintf(stderr, "encoder cleanup pending at process exit\n");
    return 1;
}
