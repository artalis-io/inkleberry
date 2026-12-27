/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Guarded private comparison. Feed two normalized embedding rows directly
 * to the first sparse mixer. No CPU activations enter the device graph. */
#include "cpu/nemochonk/attention.h"
#include "cpu/nemochonk/residual.h"
#include "engine/device_cuda.h"
#include "engine/nemochonk/attention_step.h"
#include "engine/nemochonk/residual_step.h"
#include "cuda_abi.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    ifn_nano_scaled_scratch scaled;
    ifn_nano_attention_scratch attention;
    ifn_nano_residual_scratch residual;
    ifn_nano_device_rows embedding;
    float input[3072];
} ifn_attention_device;

typedef struct {
    ifn_nano_query query;
    ifn_nano_attention_scratch actual;
    ifn_nano_attention_status status;
    ifn_nano_streams embedding;
    float input[3072], index[256], key[512], value[512];
} ifn_attention_host;

static int ifn_compare(const char *label, const float *a, const float *b, size_t count) {
    double max = 0, mean = 0;
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        double err = fabs((double)a[i] - b[i]);
        if (!isfinite(err))
            return 1;
        mean += err / (double)count;
        max = fmax(max, err);
        bad += err != 0;
    }
    printf("%s %zu/%zu misses max %.9g mean %.9g\n", label, bad, count, max, mean);
    return bad != 0;
}

static int ifn_trial(const ifn_nano_text *text, ifn_nano_device_history *h, ifn_attention_device *d,
                     ifn_attention_host *host) {
    const ifn_nano_block *b = text->blocks + 3;
    if (b->mixer != '*')
        return 1;
    ifn_nano_cache cache = {2, host->index, host->key, host->value};
    for (size_t pos = 0; pos < 2; pos++) {
        uint32_t token = pos ? 42u : 1u;
        ifn_nano_query *q = &host->query;
        ifn_nano_attention_scratch *a = &host->actual;
        if (ifn_nano_embed(text, token, &host->embedding) ||
            ifn_nano_read(&b->attention, &host->embedding, host->input) ||
            ifn_nano_attend(&b->sparse, host->input, pos, &cache, q) ||
            ifn_nano_device_embed(h, text, token, &d->residual, &d->embedding) ||
            ifn_nano_device_read(h, &b->attention, &d->residual, &d->embedding, d->input) ||
            ifn_nano_device_attention(h, 0, &b->sparse, d->input, &d->attention, &d->scaled,
                                      &host->status) ||
            h->memory.copy(h->memory.context, a, &d->attention, sizeof *a, IFN_COPY_D2H,
                           h->stream) ||
            h->memory.sync(h->memory.context, h->stream))
            return 1;
        int failed = memcmp(q->ids, a->work.ids, (pos + 1) * sizeof(uint32_t)) != 0;
        printf("position %zu ordered selection mismatch %d\n", pos, failed);
        failed |= ifn_compare("query norm", a->normalized, q->normalized, 3072);
        failed |= ifn_compare("Q", a->q, q->q, 4096);
        failed |= ifn_compare("index Q", a->iq, q->iq, 512);
        failed |= ifn_compare("coefficients", a->coeff, q->coeff, 4);
        failed |= ifn_compare("index", a->index, host->index + pos * 128, 128);
        failed |= ifn_compare("K", a->key, host->key + pos * 256, 256);
        failed |= ifn_compare("V", a->value, host->value + pos * 256, 256);
        failed |= ifn_compare("heads", a->attended, q->attended, 4096);
        failed |= ifn_compare("output", a->output, q->output, 3072);
        if (failed || ifn_nano_history_finish(h, NULL, NULL))
            return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {0};
    ifn_nano_text text = {0};
    ifn_nano_device_history h = {0};
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    void *s = NULL, *storage = NULL;
    ifn_attention_host *host = calloc(1, sizeof *host);
    int failed = !host || ifn_nano_open(argv[1], 2, NULL, &owner) ||
                 ifn_nano_bind_text(&owner, &text) || b.enter(b.context, 0, &scope) ||
                 b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof(ifn_attention_device)) ||
                 ifn_nano_history_prepare(&h, 2, 64u << 20, &b, s, ifn_cuda_memset_async) ||
                 ifn_trial(&text, &h, storage, host);
    if (ifn_nano_history_close(&h))
        return 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    ifn_nano_close(&owner);
    free(host);
    return failed;
}
