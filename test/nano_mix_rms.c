/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private regression and timing fixture for the fused residual read. */
#include "engine/device_cuda.h"
#include "engine/ordered/residual.h"
#ifdef IFN_PREPARED_READ_CONTROL
#include "engine/ordered/scaled.h"
#endif
#include "platform/host_clock.h"
#ifdef IFN_RMS_ROW_PROBE
#include "core/sha256.h"
#endif
#include <stdio.h>
#include <string.h>

typedef struct {
    float rows[3 * 3072], actual[3072], expected[3072];
    uint16_t gain[3072], logits[3];
    float paired[3072], other[3072], reference[3072];
    uint16_t second[3072], gates[3];
#ifdef IFN_PREPARED_READ_CONTROL
    float factors[6], written[9216], original[9216], inplace[9216];
#ifdef IFN_MIX_REGISTER_CONTROL
    float offset_rows[9217];
#endif
    uint16_t prepared[3], other_prepared[3];
#endif
} ifn_mix_case;

static int ifn_read(ifn_mix_case *d, void *s, int fused) {
#ifdef IFN_PREPARED_READ_CONTROL
    if (fused)
        return ifn_checked_mix_rms(d->rows, d->prepared, d->gain, 3072, 3, 1e-5f, d->actual, s);
#else
    if (fused)
        return ifn_checked_mix_rms(d->rows, d->logits, d->gain, 3072, 3, 1e-5f, d->actual, s);
#endif
    return ifn_checked_stream_mix(d->rows, d->logits, 3072, 3, d->expected, s) ||
           ifn_checked_rms(d->expected, d->gain, 3072, 1e-5f, d->expected, s);
}

static int ifn_pair(ifn_mix_case *d, void *s, float *second) {
#ifdef IFN_PREPARED_READ_CONTROL
    return ifn_checked_mix_rms_pair(d->rows, d->prepared, d->gain, d->paired, d->other_prepared,
                                    d->second, second, 3072, 3, 1e-5f, s);
#else
    return ifn_checked_mix_rms_pair(d->rows, d->logits, d->gain, d->paired, d->gates, d->second,
                                    second, 3072, 3, 1e-5f, s);
#endif
}

static int ifn_probe(ifn_device_backend *b, ifn_mix_case *d, ifn_mix_case *h, void *s) {
    if (!ifn_checked_mix_rms(d->rows, d->logits, d->gain, 3071, 3, 1e-5f, d->actual, s) ||
        !ifn_checked_mix_rms(d->rows, d->logits, d->gain, 3072, 2, 1e-5f, d->actual, s) ||
        !ifn_checked_mix_rms(d->rows, d->logits, d->gain, 3072, 3, 0, d->actual, s) ||
        !ifn_checked_mix_rms(d->rows, d->logits, d->gain, 3072, 3, 1e-5f, d->rows, s))
        return 1;
    if (!ifn_pair(d, s, d->paired + 1) || !ifn_pair(d, s, d->rows + 3072) ||
        !ifn_pair(d, s, NULL) || !ifn_pair(d, NULL, d->other))
        return 1;
#ifdef IFN_PREPARED_READ_CONTROL
    if (!ifn_checked_prepared_write(d->rows, d->actual, d->factors, d->rows + 1, s) ||
        !ifn_checked_prepared_write(d->rows, d->actual, d->factors, d->actual, s) ||
        !ifn_checked_prepared_write(d->rows, d->actual, NULL, d->rows, s))
        return 1;
    if (!ifn_checked_prepare_read(NULL, 3, s) || !ifn_checked_prepare_read(d->prepared, 2, s) ||
        !ifn_checked_prepare_read(d->prepared, 3, NULL) ||
        !ifn_checked_prepare_read((uint16_t *)((uint8_t *)d->prepared + 1), 3, s))
        return 1;
#endif
    unsigned state = 17;
    for (unsigned t = 0; t < 64; ++t) {
        h->logits[0] = (uint16_t)(0xbf00 + t);
        h->logits[1] = 0;
        h->gates[0] = 0x3f80;
        h->gates[1] = (uint16_t)(0x3e00 + t);
        h->gates[2] = 0xc300;
        memset(h->paired, 0xff, sizeof h->paired);
        memset(h->other, 0xff, sizeof h->other);
        h->logits[2] = t == 1 ? 0x4300 : 0x3f82;
        for (unsigned i = 0; i < 3072; ++i) {
            h->second[i] = (uint16_t)(0xbf00 + i % 64);
            h->gain[i] = (uint16_t)(0x3f40 + i % 128);
            for (unsigned j = 0; j < 3; ++j) {
                state = state * 1664525u + 1013904223u;
                h->rows[3072 * j + i] = t ? (float)((int)(state >> 16) - 32768) / 8192.0f : 0;
            }
        }
#ifdef IFN_PREPARED_READ_CONTROL
        memcpy(h->inplace, h->rows, sizeof h->rows);
        memcpy(h->prepared, h->logits, sizeof h->logits);
        memcpy(h->other_prepared, h->gates, sizeof h->gates);
#endif
        if (b->copy(b->context, d, h, sizeof *d, IFN_COPY_H2D, s) ||
#ifdef IFN_PREPARED_READ_CONTROL
            ifn_checked_prepare_read(d->prepared, 3, s) ||
            ifn_checked_prepare_read(d->other_prepared, 3, s) ||
#endif
            ifn_read(d, s, 0) || ifn_read(d, s, 1) ||
            ifn_checked_stream_mix(d->rows, d->gates, 3072, 3, d->reference, s) ||
            ifn_checked_rms(d->reference, d->second, 3072, 1e-5f, d->reference, s) ||
            ifn_pair(d, s, d->other) ||
#ifdef IFN_PREPARED_READ_CONTROL
            ifn_checked_write_factors(d->logits, d->gates, d->factors, s) ||
            ifn_checked_stream_write(d->rows, d->actual, NULL, d->logits, d->gates, 3072, 3,
                                     d->original, s) ||
            ifn_checked_prepared_write(d->rows, d->actual, d->factors, d->written, s) ||
            ifn_checked_prepared_write(d->inplace, d->actual, d->factors, d->inplace, s) ||
#endif
            b->copy(b->context, h, d, sizeof *h, IFN_COPY_D2H, s) || b->sync(b->context, s) ||
            memcmp(h->actual, h->expected, sizeof h->actual) ||
#ifdef IFN_PREPARED_READ_CONTROL
            memcmp(h->written, h->original, sizeof h->original) ||
            memcmp(h->inplace, h->original, sizeof h->original) ||
#endif
            memcmp(h->paired, h->expected, sizeof h->paired) ||
            memcmp(h->other, h->reference, sizeof h->other))
            return 1;
    }
#ifdef IFN_MIX_REGISTER_CONTROL
    /* Scalar-aligned rows and outputs are legal even without vector alignment. */
    float *offset = d->offset_rows + 1;
    if (b->copy(b->context, offset, h->rows, sizeof h->rows, IFN_COPY_H2D, s) ||
        ifn_checked_mix_rms_pair(offset, d->prepared, d->gain, d->original + 1, d->other_prepared,
                                 d->second, d->original + 3073, 3072, 3, 1e-5f, s) ||
        b->copy(b->context, h->original, d->original + 1, 6144 * sizeof(float), IFN_COPY_D2H, s) ||
        b->sync(b->context, s) || memcmp(h->original, h->expected, sizeof h->expected) ||
        memcmp(h->original + 3072, h->reference, sizeof h->reference))
        return 1;
    puts("offset paired reads matched");
#endif
    puts("64 paired reads matched");
    puts("64 mixtures matched");
#ifdef IFN_RMS_ROW_PROBE
    for (unsigned arm = 0; arm < 2; ++arm) {
        for (unsigned rep = 0; rep < 8; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned j = 0; j < 512; ++j)
                if (arm ? ifn_checked_layer_norm(d->rows, d->gain, d->second, 3072, 1e-5f,
                                                 d->actual, s)
                        : ifn_checked_rms(d->rows, d->gain, 768, 1e-5f, d->actual, s))
                    return 1;
            if (b->sync(b->context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            if (rep)
                printf("row %u us %.4f\n", arm, (double)(end - start) / 512000.0);
        }
        size_t bytes = (arm ? 3072 : 768) * sizeof(float);
        unsigned char digest[32];
        char hex[65];
        if (b->copy(b->context, h->actual, d->actual, bytes, IFN_COPY_D2H, s) ||
            b->sync(b->context, s) || !ifn_sha256_hash(h->actual, bytes, digest))
            return 1;
        ifn_sha256_hex(digest, hex);
        printf("digest %u %s\n", arm, hex);
    }
#endif
    for (unsigned arm = 0; arm < 4; ++arm)
        for (unsigned rep = 0; rep < 8; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned j = 0; j < 512; ++j)
                if (arm == 3 ? ifn_pair(d, s, d->other) : ifn_read(d, s, arm == 1))
                    return 1;
            if (b->sync(b->context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            if (rep)
                printf("arm %u us %.4f\n", arm, (double)(end - start) / 512000.0);
        }
    return 0;
}

int main(void) {
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    ifn_mix_case h = {0};
    void *s = NULL, *d = NULL;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &d, sizeof h) || ifn_probe(&b, d, &h, s);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (d && b.release(b.context, d))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
