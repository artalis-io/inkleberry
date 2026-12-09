/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Geometry/latency diagnostic only; synthetic activations are not image support. */
#include "engine_vision_patch.h"
#include "host_clock.h"
#include "sha256.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision scale:%d: %s (%s)\n", __LINE__, #x, ifn_last_error());         \
            goto fail;                                                                             \
        }                                                                                          \
    } while (0)

static int ifn_vision_scale_write(const char *folder, const char *name, const void *data,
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

static size_t ifn_vision_scale_number(const char *s) {
    if (!*s)
        return 0;
    size_t n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || n > 2048)
            return 0;
        n = n * 10 + (size_t)(*s - '0');
    }
    return n <= 2048 ? n : 0;
}

typedef struct {
    uint64_t deadline, last, max_gap, observed;
    size_t polls;
} ifn_vision_scale_cancel;

/* Test-only observation around the unchanged backend; no runtime scheduler. */
static ifn_vision_scale_cancel *ifn_vision_scale_active;
typedef int32_t (*ifn_vision_scale_operation)(int32_t, const ifn_cuda_c_vision_block *, void *,
                                              void *, int32_t, int32_t, int32_t);
static ifn_vision_scale_operation ifn_vision_scale_original;

static int32_t ifn_vision_scale_stage(int32_t stage, const ifn_cuda_c_vision_block *io, void *blas,
                                      void *stream, int32_t head, int32_t first, int32_t count) {
    if (stage == IFN_VB_ATTEND && ifn_vision_scale_active && !ifn_vision_scale_active->deadline) {
        uint64_t now = ifn_host_now_ns();
        if (!now || now > UINT64_MAX - UINT64_C(1000000))
            return 1;
        ifn_vision_scale_active->deadline = now + UINT64_C(1000000);
        ifn_vision_scale_active->last = now;
    }
    return ifn_vision_scale_original(stage, io, blas, stream, head, first, count);
}

static bool ifn_vision_scale_poll(void *context) {
    ifn_vision_scale_cancel *c = context;
    uint64_t now = ifn_host_now_ns();
    ++c->polls;
    if (!now)
        return true;
    if (!c->deadline)
        return false; /* Arm only once real attention starts. */
    if (now >= c->last && now - c->last > c->max_gap)
        c->max_gap = now - c->last;
    c->last = now;
    if (now >= c->deadline) {
        c->observed = now;
        return true;
    }
    return false;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(
            stderr,
            "usage: vision-block-scale CHECKPOINT ROWS COLS TILE REPETITIONS NEW-EMPTY-OUTPUT\n");
        return 2;
    }
    size_t rows = ifn_vision_scale_number(argv[2]), cols = ifn_vision_scale_number(argv[3]);
    size_t tile = ifn_vision_scale_number(argv[4]), reps = ifn_vision_scale_number(argv[5]);
    if (!rows || !cols || rows > 2048 / cols || !tile || !reps || reps > 5)
        return 2;
    size_t positions = rows * cols * 4 + 1, bytes = positions * 1024 * 2;
    ifn_safetensors *file = NULL;
    ifn_vision_patch_owner *owner = NULL;
    uint16_t *input = NULL, *output = NULL;
    input = malloc(bytes);
    output = malloc(bytes);
    IFN_CHECK(input && output);
    for (size_t i = 0; i < bytes / 2; ++i) {
        uint32_t v = (uint32_t)i * UINT32_C(1664525) + UINT32_C(1013904223);
        input[i] = (uint16_t)(((v >> 16) & 0x807fu) | 0x3f00u);
    }
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    ifn_vision_patch_backend backend = ifn_vision_patch_cuda_backend();
    ifn_vision_scale_original = backend.block_stage;
    backend.block_stage = ifn_vision_scale_stage;
    IFN_CHECK(ifn_vision_patch_create(rows * cols, 0, NULL, &backend, &owner) == IFN_OK);
    IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
    IFN_CHECK(ifn_vision_block_prepare(owner, file, tile) == IFN_OK);
    ifn_safetensors_close(file);
    file = NULL;
    IFN_CHECK(ifn_vision_block_probe(owner, rows, cols, input, bytes, NULL, NULL) == IFN_OK);
    IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, bytes) == IFN_OK);
    unsigned char first[32], current[32];
    IFN_CHECK(ifn_sha256_hash(output, bytes, first));
    uint64_t elapsed[5] = {0};
    for (size_t i = 0; i < reps; ++i) {
        uint64_t start = ifn_host_now_ns();
        IFN_CHECK(start &&
                  ifn_vision_block_probe(owner, rows, cols, input, bytes, NULL, NULL) == IFN_OK);
        uint64_t end = ifn_host_now_ns();
        IFN_CHECK(end >= start);
        elapsed[i] = end - start;
        IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, bytes) == IFN_OK);
        IFN_CHECK(ifn_sha256_hash(output, bytes, current) && !memcmp(first, current, 32));
    }
    /* Expire in real attention, rather than during host input validation/copy. */
    uint64_t start = ifn_host_now_ns();
    IFN_CHECK(start && start <= UINT64_MAX - UINT64_C(1000000));
    ifn_vision_scale_cancel cancel = {0};
    ifn_vision_scale_active = &cancel;
    ifn_status status =
        ifn_vision_block_probe(owner, rows, cols, input, bytes, ifn_vision_scale_poll, &cancel);
    uint64_t end = ifn_host_now_ns();
    ifn_vision_scale_active = NULL;
    IFN_CHECK(end >= start && cancel.last && cancel.deadline);
    IFN_CHECK(status == IFN_OK || status == IFN_CANCELLED);
    if (status == IFN_CANCELLED) {
        IFN_CHECK(cancel.observed >= cancel.deadline);
        IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, bytes) ==
                  IFN_INVALID_ARGUMENT);
    }
    IFN_CHECK(ifn_vision_block_probe(owner, rows, cols, input, bytes, NULL, NULL) == IFN_OK);
    IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, bytes) == IFN_OK);
    IFN_CHECK(ifn_sha256_hash(output, bytes, current) && !memcmp(first, current, 32));
    IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner);
    IFN_CHECK(ifn_vision_scale_write(argv[6], "input.bf16", input, bytes));
    IFN_CHECK(ifn_vision_scale_write(argv[6], "output.bf16", output, bytes));
    char ih[65], oh[65];
    unsigned char digest[32];
    IFN_CHECK(ifn_sha256_hash(input, bytes, digest));
    ifn_sha256_hex(digest, ih);
    ifn_sha256_hex(first, oh);
    char receipt[2048];
    int n = snprintf(
        receipt, sizeof receipt,
        "{\"format_version\":1,\"input_kind\":\"synthetic-block-activations-v1\",\"rows\":%zu,"
        "\"cols\":%zu,\"positions\":%zu,\"tile\":%zu,\"repetitions\":%zu,\"elapsed_ns\":[%llu,%llu,"
        "%llu,%llu,%llu],\"cancel_phase\":\"attention\",\"cancelled\":%s,\"cancel_deadline_ns\":"
        "1000000,\"cancel_elapsed_ns\":%"
        "llu,\"cancel_overrun_ns\":%llu,\"max_poll_gap_ns\":%llu,\"repeat_exact\":true,\"recovery_"
        "exact\":true,\"cleanup\":true,\"input_sha256\":\"%s\",\"output_sha256\":\"%s\"}\n",
        rows, cols, positions, tile, reps, (unsigned long long)elapsed[0],
        (unsigned long long)elapsed[1], (unsigned long long)elapsed[2],
        (unsigned long long)elapsed[3], (unsigned long long)elapsed[4],
        status == IFN_CANCELLED ? "true" : "false",
        (unsigned long long)(end - (cancel.deadline - UINT64_C(1000000))),
        (unsigned long long)(status == IFN_CANCELLED ? end - cancel.deadline : 0),
        (unsigned long long)cancel.max_gap, ih, oh);
    IFN_CHECK(n > 0 && (size_t)n < sizeof receipt &&
              ifn_vision_scale_write(argv[6], "native.json", receipt, (size_t)n));
    free(input);
    free(output);
    printf("vision scale: %zux%zu, %zu positions, %zu repetitions, cancellation/recovery passed\n",
           rows, cols, positions, reps);
    return 0;
fail:
    free(input);
    free(output);
    ifn_safetensors_close(file);
    if (ifn_vision_patch_destroy(&owner) != IFN_OK)
        fprintf(stderr, "scale cleanup pending at process exit\n");
    return 1;
}
