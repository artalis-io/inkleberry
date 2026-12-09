/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_vision_patch.h"
#include "sha256.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision block:%d %s: %s\n", __LINE__, #x, ifn_last_error());           \
            goto fail;                                                                             \
        }                                                                                          \
    } while (0)

static uint16_t ifn_vision_test_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    return (uint16_t)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

static bool ifn_vision_test_cancel(void *context) {
    return ++*(unsigned *)context == 10;
}

static int ifn_vision_test_write(const char *folder, const char *name, const void *data,
                                 size_t bytes) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", folder, name);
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

static int ifn_vision_test_read(const char *folder, const char *name, void *data, size_t bytes) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", folder, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 0;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    int ok = fread(data, 1, bytes, f) == bytes && fgetc(f) == EOF;
    if (fclose(f))
        ok = 0;
    return ok;
}

/* Independent noncausal/head-isolation/tile-tail probe. No model needed. */
static int ifn_vision_test_attention(void) {
    ifn_vision_patch_backend b = ifn_vision_patch_cuda_backend();
    ifn_device_scope scope = {-1, NULL};
    void *stream = NULL, *blas = NULL;
    int ok = 0;
    ifn_cuda_c_vision_block io = {0};
    io.rows = io.cols = 1;
    io.tile_rows = 7;
    uint16_t zeros[5 * 1024] = {0}, keys[5 * 1024] = {0}, queries[5 * 1024] = {0}, values[5 * 1024],
                       output[5 * 1024];
    const unsigned buffers[] = {IFN_VB_Q_ROTATED, IFN_VB_K_ROTATED, IFN_VB_V,
                                IFN_VB_CONTEXT,   IFN_VB_SCORES,    IFN_VB_PROBABILITIES,
                                IFN_VB_UP,        IFN_VB_ACTIVATED};
    if (b.memory.enter(b.memory.context, 0, &scope) ||
        b.memory.stream_create(b.memory.context, &stream) || b.blas_create(&blas, stream))
        goto cleanup;
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; ++i)
        if (b.memory.allocate(b.memory.context, &io.buffers[buffers[i]],
                              (buffers[i] == IFN_VB_UP || buffers[i] == IFN_VB_ACTIVATED)
                                  ? 4 * sizeof zeros
                                  : sizeof zeros))
            goto cleanup;
    for (unsigned row = 0; row < 5; ++row)
        for (unsigned head = 0; head < 16; ++head)
            for (unsigned c = 0; c < 64; ++c)
                values[row * 1024 + head * 64 + c] = ifn_vision_test_bf16((float)(head + 1 + row));
    for (int selective = 0; selective < 2; ++selective) {
        if (selective) {
            for (unsigned row = 0; row < 5; ++row)
                queries[row * 1024] = ifn_vision_test_bf16(1);
            keys[4 * 1024] = ifn_vision_test_bf16(8);
        }
        if (b.memory.copy(b.memory.context, io.buffers[IFN_VB_Q_ROTATED], queries, sizeof queries,
                          0, stream) ||
            b.memory.copy(b.memory.context, io.buffers[IFN_VB_K_ROTATED], keys, sizeof keys, 0,
                          stream) ||
            b.memory.copy(b.memory.context, io.buffers[IFN_VB_V], values, sizeof values, 0, stream))
            goto cleanup;
        const int tiles[] = {1, 3, 7};
        for (size_t tile = 0; tile < 3; ++tile) {
            io.tile_rows = tiles[tile];
            if (b.memory.copy(b.memory.context, io.buffers[IFN_VB_CONTEXT], zeros, sizeof zeros, 0,
                              stream))
                goto cleanup;
            for (int head = 0; head < 16; ++head)
                for (int first = 0; first < 5; first += io.tile_rows) {
                    int count = 5 - first;
                    if (count > io.tile_rows)
                        count = io.tile_rows;
                    if (b.block_stage(IFN_VB_ATTEND, &io, blas, stream, head, first, count) ||
                        b.memory.sync(b.memory.context, stream))
                        goto cleanup;
                }
            if (b.memory.copy(b.memory.context, output, io.buffers[IFN_VB_CONTEXT], sizeof output,
                              1, stream) ||
                b.memory.sync(b.memory.context, stream))
                goto cleanup;
            for (unsigned row = 0; row < 5; ++row)
                for (unsigned head = 0; head < 16; ++head)
                    for (unsigned c = 0; c < 64; ++c) {
                        float total = 0;
                        for (unsigned j = 0; j < 5; ++j) {
                            float probability = 0.2f;
                            if (selective && head == 0)
                                probability = (float)((j == 4 ? exp(1.0) : 1.0) / (4 + exp(1.0)));
                            uint32_t bits = (uint32_t)ifn_vision_test_bf16(probability) << 16;
                            float rounded;
                            memcpy(&rounded, &bits, 4);
                            total += rounded * (float)(head + 1 + j);
                        }
                        if (output[row * 1024 + head * 64 + c] != ifn_vision_test_bf16(total))
                            goto cleanup;
                    }
        }
    }
    {
        uint16_t up[5 * 4096], activated[5 * 4096];
        for (size_t i = 0; i < 5 * 4096; ++i)
            up[i] = ifn_vision_test_bf16((float)((int)(i % 9) - 4));
        if (b.memory.copy(b.memory.context, io.buffers[IFN_VB_UP], up, sizeof up, 0, stream) ||
            b.block_stage(IFN_VB_GELU, &io, blas, stream, 0, 0, 0) ||
            b.memory.sync(b.memory.context, stream) ||
            b.memory.copy(b.memory.context, activated, io.buffers[IFN_VB_ACTIVATED],
                          sizeof activated, 1, stream) ||
            b.memory.sync(b.memory.context, stream))
            goto cleanup;
        for (size_t i = 0; i < 5 * 4096; ++i) {
            double x = (double)((int)(i % 9) - 4);
            float ideal = (float)(0.5 * x * (1.0 + erf(x / sqrt(2.0))));
            uint32_t bits = (uint32_t)activated[i] << 16;
            float actual;
            memcpy(&actual, &bits, 4);
            if (fabs((double)actual - ideal) > fabs((double)ideal) / 64 + 1e-5)
                goto cleanup;
        }
    }
    ok = 1;
cleanup:
    if (stream && b.memory.sync(b.memory.context, stream))
        return 0; /* Retain pending resources until this failed test process exits. */
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; ++i)
        if (io.buffers[buffers[i]] && b.memory.release(b.memory.context, io.buffers[buffers[i]]))
            ok = 0;
    if (blas && b.blas_destroy(blas))
        ok = 0;
    if (stream && b.memory.stream_destroy(b.memory.context, stream))
        ok = 0;
    if (scope.device >= 0 && b.memory.leave(b.memory.context, &scope))
        ok = 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: vision-block CHECKPOINT REFERENCE-INPUTS NEW-EMPTY-OUTPUT\n");
        return 2;
    }
    ifn_safetensors *file = NULL;
    ifn_vision_patch_owner *owner = NULL;
    void *input = NULL, *snapshot = NULL;
    IFN_CHECK(ifn_vision_test_attention());
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    static const char *const roles[] = {"ln_1.weight",
                                        "ln_1.bias",
                                        "ln_2.weight",
                                        "ln_2.bias",
                                        "ls_1.gamma",
                                        "ls_2.gamma",
                                        "self_attn.q_proj.weight",
                                        "self_attn.q_proj.bias",
                                        "self_attn.k_proj.weight",
                                        "self_attn.k_proj.bias",
                                        "self_attn.v_proj.weight",
                                        "self_attn.v_proj.bias",
                                        "self_attn.out_proj.weight",
                                        "self_attn.out_proj.bias",
                                        "mlp.c_fc.weight",
                                        "mlp.c_fc.bias",
                                        "mlp.c_proj.weight",
                                        "mlp.c_proj.bias"};
    char weight_hashes[IFN_VB_WEIGHTS][65];
    for (size_t i = 0; i < IFN_VB_WEIGHTS; ++i) {
        char name[128];
        (void)snprintf(name, sizeof name, "model.visual.backbone.layers.0.%s", roles[i]);
        const void *data = NULL;
        size_t bytes = 0;
        unsigned char digest[32];
        IFN_CHECK(ifn_safetensors_named_data(file, name, &data, &bytes) == IFN_OK &&
                  ifn_sha256_hash(data, bytes, digest));
        ifn_sha256_hex(digest, weight_hashes[i]);
    }
    ifn_vision_patch_backend backend = ifn_vision_patch_cuda_backend();
    IFN_CHECK(ifn_vision_patch_create(64, 0, NULL, &backend, &owner) == IFN_OK);
    IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
    IFN_CHECK(ifn_vision_block_prepare(owner, file, 7) == IFN_OK);
    ifn_safetensors_close(file);
    file = NULL;
    float frequencies[16];
    IFN_CHECK(ifn_vision_block_frequencies(owner, frequencies) == IFN_OK);
    IFN_CHECK(ifn_vision_test_write(argv[3], "frequencies.f32", frequencies, sizeof frequencies));
    static const unsigned cases[][3] = {{1, 1, 3}, {40, 40, 3}, {41, 41, 3},  {41, 39, 4},
                                        {9, 9, 4}, {81, 41, 4}, {641, 41, 3}, {41, 641, 4}};
    static const char *const stages[] = {
        "input",     "norm1",    "q",     "k",  "v",         "q_rotated", "k_rotated", "context",
        "projected", "residual", "norm2", "up", "activated", "down",      "output"};
    for (size_t test = 0; test < 8; ++test) {
        unsigned w = cases[test][0], h = cases[test][1], channels = cases[test][2];
        size_t rows = (h + 39) / 40, cols = (w + 39) / 40, positions = rows * cols * 4 + 1;
        size_t bytes = positions * 1024 * 2;
        input = malloc(bytes);
        IFN_CHECK(input);
        char name[128];
        (void)snprintf(name, sizeof name, "%ux%u-c%u.input.bf16", w, h, channels);
        IFN_CHECK(ifn_vision_test_read(argv[2], name, input, bytes));
        unsigned polls = 0;
        IFN_CHECK(ifn_vision_block_probe(owner, rows, cols, input, bytes, ifn_vision_test_cancel,
                                         &polls) == IFN_CANCELLED);
        IFN_CHECK(ifn_vision_block_probe(owner, rows, cols, input, bytes, NULL, NULL) == IFN_OK);
        char hashes[IFN_VB_OUTPUT + 1][65];
        for (unsigned pass = 0; pass < 2; ++pass) {
            if (pass)
                IFN_CHECK(ifn_vision_block_probe(owner, rows, cols, input, bytes, NULL, NULL) ==
                          IFN_OK);
            for (unsigned stage = 0; stage <= IFN_VB_OUTPUT; ++stage) {
                size_t length = positions *
                                ((stage == IFN_VB_UP || stage == IFN_VB_ACTIVATED) ? 4096 : 1024) *
                                2;
                snapshot = malloc(length);
                IFN_CHECK(snapshot);
                IFN_CHECK(ifn_vision_block_read(owner, stage, snapshot, length) == IFN_OK);
                unsigned char digest[32];
                char hex[65];
                IFN_CHECK(ifn_sha256_hash(snapshot, length, digest));
                ifn_sha256_hex(digest, hex);
                if (!pass) {
                    memcpy(hashes[stage], hex, sizeof hex);
                    (void)snprintf(name, sizeof name, "%ux%u-c%u.%s.bf16", w, h, channels,
                                   stages[stage]);
                    IFN_CHECK(ifn_vision_test_write(argv[3], name, snapshot, length));
                } else
                    IFN_CHECK(!strcmp(hex, hashes[stage]));
                free(snapshot);
                snapshot = NULL;
            }
        }
        free(input);
        input = NULL;
    }
    /* Native parent handoff: the actual normalized patch features stay on GPU. */
    float pixels[4800] = {0};
    unsigned char before[5 * 1024 * 2], after[sizeof before];
    IFN_CHECK(ifn_vision_patch_run(owner, 1, 1, pixels, 4800, NULL, NULL) == IFN_OK);
    IFN_CHECK(ifn_vision_patch_read(owner, IFN_VISION_NORMALIZED, before, sizeof before) == IFN_OK);
    IFN_CHECK(ifn_vision_block_run(owner, NULL, NULL) == IFN_OK);
    IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_INPUT, after, sizeof after) == IFN_OK &&
              !memcmp(before, after, sizeof before));
    IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner);
    char receipt[4096];
    size_t used = 0;
    int n = snprintf(receipt, sizeof receipt,
                     "{\"format_version\":1,\"cases\":8,\"snapshots\":120,\"repeat_exact\":true,"
                     "\"cancel_recovery\":true,\"cleanup\":true,\"attention_closed_form\":true,"
                     "\"gelu_closed_form\":true,"
                     "\"native_parent_handoff\":true,\"tile_rows\":7,\"weight_sha256\":[");
    IFN_CHECK(n > 0 && (size_t)n < sizeof receipt);
    used = (size_t)n;
    for (size_t i = 0; i < IFN_VB_WEIGHTS; ++i) {
        n = snprintf(receipt + used, sizeof receipt - used, "%s\"%s\"", i ? "," : "",
                     weight_hashes[i]);
        IFN_CHECK(n > 0 && (size_t)n < sizeof receipt - used);
        used += (size_t)n;
    }
    n = snprintf(receipt + used, sizeof receipt - used, "]}\n");
    IFN_CHECK(n > 0 && (size_t)n < sizeof receipt - used);
    used += (size_t)n;
    IFN_CHECK(ifn_vision_test_write(argv[3], "native.json", receipt, used));
    puts("vision block: 120 captures, closed-form attention/head isolation, cancellation, repeat "
         "and parent handoff passed");
    return 0;
fail:
    free(input);
    free(snapshot);
    ifn_safetensors_close(file);
    if (ifn_vision_patch_destroy(&owner) != IFN_OK)
        fprintf(stderr, "block cleanup pending at process exit\n");
    return 1;
}
