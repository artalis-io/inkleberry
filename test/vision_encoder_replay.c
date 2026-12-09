/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Diagnostic only: replay pinned CPU hidden states through the same GPU loop. */
#include "engine_vision_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "encoder replay:%d %s (%s)\n", __LINE__, #x, ifn_last_error());        \
            goto fail;                                                                             \
        }                                                                                          \
    } while (0)

static int ifn_vision_replay_file(const char *folder, const char *name, void *data, size_t bytes,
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

int main(int argc, char **argv) {
    if (argc != 5 || (strcmp(argv[3], "7") && strcmp(argv[3], "12")))
        return 2;
    unsigned index = !strcmp(argv[3], "7") ? 7 : 12;
    size_t rows = index == 7 ? 17 : 16, cols = index == 7 ? 2 : 32, tokens = rows * cols,
           bytes = (tokens * 4 + 1) * 2048;
    ifn_safetensors *file = NULL;
    ifn_vision_patch_owner *owner = NULL;
    void *out = NULL;
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    ifn_vision_patch_backend backend = ifn_vision_patch_cuda_backend();
    IFN_CHECK(ifn_vision_patch_create(tokens, 0, NULL, &backend, &owner) == IFN_OK);
    IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
    IFN_CHECK(ifn_vision_encoder_prepare(owner, file, 64) == IFN_OK);
    ifn_safetensors_close(file);
    file = NULL;
    out = malloc(tokens * 2304 * 2);
    IFN_CHECK(out);
    const unsigned checkpoints[] = {0, 4, 8, 12, 16, 20, 23};
    for (size_t i = 0; i < sizeof checkpoints / sizeof checkpoints[0]; ++i) {
        unsigned checkpoint = checkpoints[i];
        char name[128];
        (void)snprintf(name, sizeof name, "case-%02u-stage-%02u.bf16", index, checkpoint);
        IFN_CHECK(ifn_vision_replay_file(argv[2], name, owner->host_block_stage, bytes, false));
        ifn_device_scope scope = {-1, NULL};
        ifn_status status = ifn_vision_patch_enter(owner, &scope);
        if (status == IFN_OK) {
            int code =
                owner->backend.memory.copy(owner->backend.memory.context, owner->io.normalized,
                                           owner->host_block_stage, bytes, 0, owner->stream);
            if (code)
                status = ifn_vision_patch_error(code);
            ifn_status sync = ifn_vision_patch_sync(owner);
            if (status == IFN_OK)
                status = sync;
        }
        status = ifn_vision_patch_leave(owner, scope, status);
        IFN_CHECK(status == IFN_OK);
        IFN_CHECK(ifn_vision_encoder_forward(owner, rows, cols, checkpoint, owner->io.normalized,
                                             NULL, NULL, NULL, NULL) == IFN_OK);
        IFN_CHECK(ifn_vision_encoder_read(owner, out, tokens * 2304 * 2) == IFN_OK);
        (void)snprintf(name, sizeof name, "case-%02u-from-%02u.bf16", index, checkpoint);
        IFN_CHECK(ifn_vision_replay_file(argv[4], name, out, tokens * 2304 * 2, true));
    }
    IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner);
    free(out);
    puts("checkpoint replay completed (diagnostic, not qualification)");
    return 0;
fail:
    free(out);
    ifn_safetensors_close(file);
    if (ifn_vision_patch_destroy(&owner) != IFN_OK)
        fprintf(stderr, "replay cleanup pending at process exit\n");
    return 1;
}
