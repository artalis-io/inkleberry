/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private singleton only. Both devices must be reserved and guarded externally. */
#define _POSIX_C_SOURCE 200809L
#include "vision_prefill.h"
#include "sha256.h"
#include <stdio.h>
#include <time.h>

#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision:%d: %s\n", __LINE__, #x);                                      \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)

enum { IFN_VISION_STEPS = 5 };

typedef struct {
    ifn_executor *worker;
    size_t rows;
    unsigned char hash[2][32];
    int cancel_at;
    unsigned captures;
} ifn_probe;

typedef struct {
    ifn_vision_span span;
    const float *features;
} ifn_replay;

/* Independent placement, using externally rounded S-V1 rows. */
static ifn_status ifn_override(void *ctx, ifn_small_frame *frames, size_t count) {
    ifn_replay *r = ctx;
    if (r->span.first > count || r->span.count > count - r->span.first)
        return IFN_LIMIT;
    for (size_t i = 0; i < r->span.count; ++i)
        memcpy(frames[r->span.first + i].hidden, r->features + i * IFN_SMALL_WIDTH,
               sizeof frames->hidden);
    return IFN_OK;
}

static bool ifn_boundary(void *ctx, size_t layer) {
    ifn_probe *probe = ctx;
    if (probe->cancel_at >= 0)
        return layer == (size_t)probe->cancel_at;
    if (layer < 2) {
        ifn_sha256 hash;
        ifn_sha256_init(&hash);
        for (size_t i = 0; i < probe->rows; i++)
            if (!ifn_sha256_update(&hash, probe->worker->scratch[i].hidden,
                                   IFN_SMALL_WIDTH * sizeof(float)))
                return true;
        ifn_sha256_final(&hash, probe->hash[layer]);
        probe->captures++;
    }
    return false;
}

static bool ifn_cancel_image(void *ctx) {
    (void)ctx;
    return true;
}

static double ifn_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int ifn_file(const char *root, const char *name, void *data, size_t bytes, bool write) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%s", root, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, write ? "wbx" : "rb");
    if (!f)
        return 1;
    bool ok = write ? fwrite(data, 1, bytes, f) == bytes
                    : fread(data, 1, bytes, f) == bytes && fgetc(f) == EOF && !ferror(f);
    return fclose(f) != 0 || !ok;
}

typedef struct {
    unsigned char states[2][32];
    unsigned char final[IFN_VISION_STEPS][32];
    float logits[IFN_VISION_STEPS][IFN_SMALL_VOCAB];
} ifn_result;

static int ifn_trial(ifn_executor *w, ifn_small_image_source *source, const int *ids, size_t n,
                     const ifn_vision_request_image *image, ifn_replay *replay, ifn_result *out,
                     const char *label) {
    const int next[] = {40, 12, 309, 17};
    ifn_small_text_lane *lane = w->sequence.lane;
    ifn_probe probe = {.worker = w, .rows = n, .cancel_at = -1};
    w->interrupt = ifn_boundary;
    w->request = &probe;
    if (replay) {
        lane->image_rows = ifn_override;
        lane->image_context = replay;
    }
    double start = ifn_seconds();
    ifn_status rc = source ? ifn_small_image_prefill(w, ids, n, image, source, &w->allocator)
                           : ifn_step(w, ids, n);
    double prefill = ifn_seconds() - start;
    w->interrupt = NULL;
    w->request = NULL;
    if (replay) {
        lane->image_rows = NULL;
        lane->image_context = NULL;
    }
    if (rc || probe.captures != 2 || lane->image_rows || lane->image_context)
        return 1;
    memcpy(out->states, probe.hash, sizeof probe.hash);
    double decode = 0;
    for (int i = 0; i < IFN_VISION_STEPS; i++) {
        if (i) {
            start = ifn_seconds();
            if (ifn_step(w, &next[i - 1], 1))
                return 1;
            decode += ifn_seconds() - start;
        }
        if (!ifn_sha256_hash(w->final + (i ? 0 : n - 1) * IFN_SMALL_WIDTH,
                             IFN_SMALL_WIDTH * sizeof(float), out->final[i]))
            return 1;
        for (int j = 0; j < IFN_SMALL_VOCAB; j++)
            if (!isfinite(w->logits[j]))
                return 1;
        memcpy(out->logits[i], w->logits, sizeof w->logits);
    }
    printf("%s rows=%zu prefill_s=%.6f decode4_s=%.6f head=%d\n", label, n, prefill, decode,
           ifn_small_text_greedy(out->logits[0]));
    return ifn_retire(w);
}

static int ifn_case_run(ifn_executor *w, ifn_small_image_source *source, const char *root,
                        size_t first, size_t n, size_t rows, size_t cols, bool cancel) {
    int result = 1;
    const size_t cells = rows * cols, bytes = cells * IFN_SMALL_WIDTH * sizeof(float);
    float *pixels = malloc(cells * 4800 * sizeof(float)), *features = malloc(bytes);
    int *ids = malloc(n * sizeof *ids);
    ifn_result *live = calloc(1, sizeof *live), *other = calloc(1, sizeof *other);
    const char *input = cells == 4 ? "square.pixels" : "logo.pixels";
    IFN_CHECK(pixels && features && ids && live && other && first + cells <= n);
    IFN_CHECK(!ifn_file(root, input, pixels, cells * 4800 * sizeof(float), false));
    for (size_t i = 0; i < n; ++i)
        ids[i] = (i >= first && i < first + cells) ? IFN_VISION_PLACEHOLDER : 40;
    ifn_vision_request_image image = {pixels, rows, cols, cells * 4800, {first, cells, 0}};
    if (cancel) {
        ifn_small_image_source stopped = {source->encoder, ifn_cancel_image, NULL};
        IFN_CHECK(ifn_small_image_prefill(w, ids, n, &image, &stopped, &w->allocator) ==
                  IFN_CANCELLED);
        ifn_probe probe = {.worker = w, .cancel_at = 24};
        w->request = &probe;
        w->interrupt = ifn_boundary;
        ifn_status rc = ifn_small_image_prefill(w, ids, n, &image, source, &w->allocator);
        w->request = NULL;
        w->interrupt = NULL;
        IFN_CHECK(rc == IFN_CANCELLED && w->split == 24 && !w->poisoned &&
                  !w->sequence.lane->position && !w->sequence.lane->image_rows &&
                  !w->sequence.lane->image_context);
        IFN_CHECK(!ifn_small_image_prefill(w, ids, n, &image, source, &w->allocator));
        IFN_CHECK(ifn_small_image_prefill(w, ids, n, &image, source, &w->allocator) == IFN_BUSY);
        w->request = &probe;
        w->interrupt = ifn_boundary;
        rc = ifn_step(w, ids, 1);
        w->request = NULL;
        w->interrupt = NULL;
        IFN_CHECK(rc == IFN_CANCELLED && w->split == 24 && !w->poisoned &&
                  !w->sequence.lane->position);
    }
    IFN_CHECK(!ifn_trial(w, source, ids, n, &image, NULL, live, "live"));
    ifn_replay replay = {image.span, features};
    IFN_CHECK(
        !ifn_file(root, cells == 4 ? "square.native" : "logo.native", features, bytes, false));
    IFN_CHECK(!ifn_trial(w, NULL, ids, n, NULL, &replay, other, "replay"));
    IFN_CHECK(!memcmp(live, other, sizeof *live));
    IFN_CHECK(!ifn_file(root, cells == 4 ? "square.cpu" : "logo.cpu", features, bytes, false));
    IFN_CHECK(!ifn_trial(w, NULL, ids, n, NULL, &replay, other, "cpu"));
    char name[64];
    snprintf(name, sizeof name, "%zu-live.f32", n);
    IFN_CHECK(!ifn_file(root, name, live->logits, sizeof live->logits, true));
    snprintf(name, sizeof name, "%zu-cpu.f32", n);
    IFN_CHECK(!ifn_file(root, name, other->logits, sizeof other->logits, true));
    result = 0;
done:
    free(pixels);
    free(features);
    free(ids);
    free(live);
    free(other);
    return result;
}

static int ifn_questions(ifn_executor *worker, ifn_small_image_source *source, const char *root) {
    int result = 1;
    const size_t elements = 512 * 4800;
    float *pixels = malloc(elements * sizeof(float));
    const char *tasks[] = {"name", "hat", "water"};
    IFN_CHECK(pixels && !ifn_file(root, "logo.pixels", pixels, elements * sizeof(float), false));
    for (size_t j = 0; j < 3; ++j) {
        char name[64];
        int32_t prompt[4098], output[97] = {0};
        snprintf(name, sizeof name, "%s.input", tasks[j]);
        IFN_CHECK(!ifn_file(root, name, prompt, sizeof prompt, false));
        IFN_CHECK(prompt[0] >= 512 && prompt[0] <= 4096 && prompt[1] >= 0 &&
                  prompt[1] <= prompt[0] - 512);
        ifn_vision_request_image image = {pixels, 16, 32, elements, {(size_t)prompt[1], 512, 0}};
        double start = ifn_seconds();
        IFN_CHECK(!ifn_small_image_prefill(worker, prompt + 2, (size_t)prompt[0], &image, source,
                                           &worker->allocator));
        double prefill = ifn_seconds() - start;
        start = ifn_seconds();
        for (int i = 1; i <= 96; ++i) {
            int id = ifn_small_text_greedy(worker->logits);
            IFN_CHECK(id >= 0 && id < IFN_SMALL_VOCAB);
            output[0] = i;
            output[i] = id;
            if (id == 200006 || i == 96)
                break;
            IFN_CHECK(!ifn_step(worker, &id, 1));
        }
        printf("%s prefill_s=%.6f generated=%d decode_s=%.6f\n", tasks[j], prefill, output[0],
               ifn_seconds() - start);
        IFN_CHECK(!ifn_retire(worker));
        snprintf(name, sizeof name, "%s.output", tasks[j]);
        IFN_CHECK(!ifn_file(root, name, output, sizeof output, true));
    }
    result = 0;
done:
    free(pixels);
    return result;
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    setbuf(stdout, NULL);
    int result = 1;
    ifn_small_mapped *model = calloc(1, sizeof *model);
    ifn_executor *w = calloc(1, sizeof *w);
    ifn_result *before = calloc(1, sizeof *before), *after = calloc(1, sizeof *after);
    ifn_vision_patch_owner *encoder = NULL;
    ifn_small_plan plan;
    IFN_CHECK(model && w && before && after);
    IFN_CHECK(!ifn_small_map(model, argv[1], NULL));
    const ifn_safetensors *file = model->shard[IFN_SMALL_MODEL_SHARDS - 1];
    ifn_vision_patch_backend backend = ifn_vision_fp32_cuda_backend();
    IFN_CHECK(!ifn_vision_patch_create_geometry(IFN_SMALL_VISION_GEOMETRY,
                                                IFN_VISION_SMALL_MAX_CELLS, 0, NULL, &backend,
                                                IFN_VISION_FP32, &encoder));
    IFN_CHECK(!ifn_vision_patch_prepare(encoder, file) &&
              !ifn_vision_encoder_prepare(encoder, file, 64));
    IFN_CHECK(!ifn_execution_plan(1, false, &plan) && !ifn_prepare(w, model, NULL, &plan, 0));
    const int text[] = {40, 12, 309, 17, 40, 12};
    IFN_CHECK(!ifn_trial(w, NULL, text, 6, NULL, NULL, before, "text-first"));
    ifn_small_image_source source = {encoder, NULL, NULL};
    IFN_CHECK(!ifn_case_run(w, &source, argv[2], 1, 6, 2, 2, true));
    IFN_CHECK(!ifn_case_run(w, &source, argv[2], 2047, 2051, 2, 2, false));
    IFN_CHECK(!ifn_case_run(w, &source, argv[2], 1, 514, 16, 32, false));
    IFN_CHECK(!ifn_questions(w, &source, argv[2]));
    IFN_CHECK(!ifn_trial(w, NULL, text, 6, NULL, NULL, after, "text-last"));
    IFN_CHECK(!memcmp(before, after, sizeof *before));
    IFN_CHECK(!ifn_file(argv[2], "text.f32", before->logits, sizeof before->logits, true));
    result = 0;
done:
    if (w && w->model && ifn_worker_close(w))
        result = 1;
    if (ifn_vision_patch_destroy(&encoder))
        result = 1;
    if (model)
        ifn_small_unmap(model);
    free(model);
    free(w);
    free(before);
    free(after);
    if (!result) {
        char receipt[] =
            "S-V2 singleton exact replay 3/3, cancellation 3/3, text and cleanup passed\n";
        result = ifn_file(argv[2], "complete", receipt, sizeof receipt - 1, true);
    }
    if (!result)
        puts("Small vision replay, cancellation, text recovery and teardown passed");
    return result;
}
