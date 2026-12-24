/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mini_vision.h"
#include "engine_vision_patch.h"
#include "vision_input.h"
#include "sha256.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision patch:%d %s: %s\n", __LINE__, #x, ifn_last_error());           \
            goto fail;                                                                             \
        }                                                                                          \
    } while (0)

static bool ifn_vision_native_cancel(void *context) {
    unsigned *polls = context;
    return ++*polls == 3;
}

static int ifn_vision_native_write(const char *directory, const char *name, const void *data,
                                   size_t bytes) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", directory, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 0;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 0;
    int ok = fwrite(data, 1, bytes, f) == bytes;
    if (fclose(f))
        ok = 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: vision-patch CHECKPOINT NEW-EMPTY-OUTPUT\n");
        return 2;
    }
    ifn_safetensors *file = NULL;
    ifn_vision_patch_owner *owner = NULL;
    unsigned char *pixels = NULL, *snapshot = NULL, *repeated = NULL;
    float *normalized = NULL;
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    ifn_vision_weights weights;
    IFN_CHECK(ifn_vision_bind_weights(IFN_MINI_VISION_GEOMETRY, file, &weights) == IFN_OK);
    char hashes[6][65];
    for (size_t i = 0; i < 6; ++i) {
        const void *data = NULL;
        size_t bytes = 0;
        unsigned char digest[32];
        IFN_CHECK(ifn_safetensors_named_data(file, weights.tensors[i]->name, &data, &bytes) ==
                  IFN_OK);
        IFN_CHECK(ifn_sha256_hash(data, bytes, digest));
        ifn_sha256_hex(digest, hashes[i]);
    }
    ifn_vision_patch_backend backend = ifn_vision_patch_cuda_backend();
    IFN_CHECK(ifn_vision_patch_create(64, 0, NULL, &backend, &owner) == IFN_OK);
    IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
    ifn_safetensors_close(file);
    file = NULL; /* owner has independent device/host copies */
    const unsigned cases[][3] = {{1, 1, 3}, {40, 40, 3}, {41, 41, 3},  {41, 39, 4},
                                 {9, 9, 4}, {81, 41, 4}, {641, 41, 3}, {41, 641, 4}};
    const char *names[] = {"packed", "projected", "embeddings", "normalized"};
    for (size_t k = 0; k < sizeof cases / sizeof cases[0]; ++k) {
        unsigned w = cases[k][0], h = cases[k][1], channels = cases[k][2];
        size_t stride = w * channels + 7, input_bytes = h * stride;
        pixels = malloc(input_bytes);
        IFN_CHECK(pixels);
        memset(pixels, 0, input_bytes);
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 0; x < w; ++x)
                for (unsigned c = 0; c < channels; ++c)
                    pixels[y * stride + x * channels + c] =
                        (unsigned char)((17 * x + 31 * y + 79 * c) % 256);
        ifn_vision_pixels input = {pixels, input_bytes, w, h, stride, channels};
        ifn_vision_plan plan;
        IFN_CHECK(ifn_vision_plan_pixels(&input, 64, &plan) == IFN_OK);
        normalized = malloc(plan.pixel_bytes);
        IFN_CHECK(normalized);
        IFN_CHECK(ifn_vision_preprocess(&input, 64, normalized, plan.floats) == IFN_OK);
        unsigned polls = 0;
        IFN_CHECK(ifn_vision_patch_run(owner, plan.rows, plan.cols, normalized, plan.floats,
                                       ifn_vision_native_cancel, &polls) == IFN_CANCELLED);
        IFN_CHECK(ifn_vision_patch_run(owner, plan.rows, plan.cols, normalized, plan.floats, NULL,
                                       NULL) == IFN_OK);
        size_t lengths[] = {plan.bf16_bytes, plan.tokens * 4 * 1024 * 2, plan.positions * 1024 * 2,
                            plan.positions * 1024 * 2};
        for (unsigned stage = 0; stage < 4; ++stage) {
            size_t bytes = lengths[stage];
            snapshot = malloc(bytes);
            repeated = malloc(bytes);
            IFN_CHECK(snapshot && repeated);
            IFN_CHECK(ifn_vision_patch_read(owner, stage, snapshot, bytes) == IFN_OK);
            IFN_CHECK(ifn_vision_patch_run(owner, plan.rows, plan.cols, normalized, plan.floats,
                                           NULL, NULL) == IFN_OK);
            IFN_CHECK(ifn_vision_patch_read(owner, stage, repeated, bytes) == IFN_OK);
            IFN_CHECK(!memcmp(snapshot, repeated, bytes));
            char name[128];
            (void)snprintf(name, sizeof name, "%ux%u-c%u.%s.bf16", w, h, channels, names[stage]);
            IFN_CHECK(ifn_vision_native_write(argv[2], name, snapshot, bytes));
            free(snapshot);
            snapshot = NULL;
            free(repeated);
            repeated = NULL;
        }
        free(pixels);
        pixels = NULL;
        free(normalized);
        normalized = NULL;
    }
    IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner);
    char receipt[2048];
    int n = snprintf(receipt, sizeof receipt,
                     "{\"format_version\":1,\"cases\":8,\"snapshots\":32,\"repeat_exact\":true,"
                     "\"cancel_recovery\":true,\"cleanup\":true,\"weight_sha256\":[\"%s\",\"%s\","
                     "\"%s\",\"%s\",\"%s\",\"%s\"]}\n",
                     hashes[0], hashes[1], hashes[2], hashes[3], hashes[4], hashes[5]);
    IFN_CHECK(n > 0 && (size_t)n < sizeof receipt);
    IFN_CHECK(ifn_vision_native_write(argv[2], "native.json", receipt, (size_t)n));
    puts("vision patch: eight shapes, 32 snapshots, repeat equivalence and cancellation recovery "
         "passed");
    return 0;
fail:
    free(pixels);
    free(normalized);
    free(snapshot);
    free(repeated);
    ifn_safetensors_close(file);
    if (ifn_vision_patch_destroy(&owner) != IFN_OK)
        fprintf(stderr, "vision cleanup pending at process exit\n");
    return 1;
}
