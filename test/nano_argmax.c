/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Run under tools/run_cuda_smoke.py. */
#include "engine/device_cuda.h"
#include "engine/ordered/argmax.h"
#include "platform/host_clock.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    float values[262144];
    unsigned index, split, scratch[257];
} ifn_argmax_row;

static int ifn_trial(ifn_device_backend *b, void *s, ifn_argmax_row *d, ifn_argmax_row *h) {
    if (!ifn_checked_argmax(NULL, 1, &d->index, s) ||
        !ifn_checked_argmax(d->values, 0, &d->index, s) ||
        !ifn_checked_argmax(d->values, UINT_MAX, &d->index, s) ||
        !ifn_checked_argmax(d->values, 1, NULL, s) ||
        !ifn_checked_argmax(d->values, 1, &d->index, NULL))
        return 1;
    if (!ifn_checked_argmax_split(NULL, 1, &d->split, d->scratch, 1, s) ||
        !ifn_checked_argmax_split(d->values, 0, &d->split, d->scratch, 1, s) ||
        !ifn_checked_argmax_split(d->values, UINT_MAX, &d->split, d->scratch, 256, s) ||
        !ifn_checked_argmax_split(d->values, 1, NULL, d->scratch, 1, s) ||
        !ifn_checked_argmax_split(d->values, 1, &d->split, NULL, 1, s) ||
        !ifn_checked_argmax_split(d->values, 1, d->scratch, d->scratch, 1, s) ||
        !ifn_checked_argmax_split(d->values, 1, &d->split, d->scratch, 1, NULL))
        return 1;
    const unsigned sizes[] = {1,   31,  32,   33,    255,   256,   257,   511,
                              512, 513, 8193, 65535, 65536, 65537, 262144};
    for (size_t j = 0; j < sizeof sizes / sizeof *sizes; ++j) {
        unsigned n = sizes[j];
        unsigned capacity = n > 65536 ? 256 : (n + 255) / 256;
        if (!ifn_checked_argmax_split(d->values, n, &d->split, d->scratch, capacity - 1, s))
            return 1;
        for (unsigned trial = 0; trial < 11; ++trial) {
            for (unsigned i = 0; i < n; ++i)
                h->values[i] = -(float)(1 + (i * 197 + 3) % 521);
            if (trial == 1) {
                h->values[n / 2] = -0.0f;
                h->values[n - 1] = 0;
            } else if (trial == 2) {
                h->values[0] = 1;
                h->values[n - 1] = nextafterf(1, 2);
            } else if (trial == 3) {
                h->values[n / 3] = 2;
                h->values[n - 1] = 2;
            } else if (trial == 4)
                h->values[n - 1] = -INFINITY;
            else if (trial == 5)
                h->values[n / 2] = NAN;
            else if (trial == 6)
                h->values[0] = INFINITY;
            else if (trial == 7) {
                h->values[0] = 0;
                h->values[n - 1] = nextafterf(0, 1);
            } else if (trial == 8)
                for (unsigned i = 0; i < n; ++i)
                    h->values[i] = -3;
            else if (trial == 9 && n > 65536) {
                /* A later block sees the first maximum. */
                h->values[65535] = h->values[65536] = 3;
            } else if (trial == 10)
                h->values[n - 1] = NAN;
            unsigned expected = 0;
            for (unsigned i = 0; i < n; ++i) {
                if (!isfinite(h->values[i])) {
                    expected = n;
                    break;
                }
                if (h->values[i] > h->values[expected])
                    expected = i;
            }
#ifdef IFN_STATUS_PICK_CONTROL
            if (b->copy(b->context, d->values, h->values, n * sizeof(float), IFN_COPY_H2D, s))
                return 1;
            const unsigned flags[] = {0, 1, 0x80000000u};
            for (unsigned k = 0; k < 3; ++k) {
                unsigned answer;
                if (b->copy(b->context, &d->split, flags + k, sizeof answer, IFN_COPY_H2D, s) ||
                    ifn_checked_argmax_status(d->values, n, &d->split, d->scratch, capacity, s) ||
                    b->copy(b->context, &answer, &d->split, sizeof answer, IFN_COPY_D2H, s) ||
                    b->sync(b->context, s) || answer != (flags[k] ? n : expected))
                    return 1;
            }
#endif
            h->scratch[0] = UINT_MAX;
            if (b->copy(b->context, d->scratch + capacity, h->scratch, sizeof *h->scratch,
                        IFN_COPY_H2D, s) ||
                b->copy(b->context, d->values, h->values, n * sizeof(float), IFN_COPY_H2D, s) ||
                ifn_checked_argmax(d->values, n, &d->index, s) ||
                ifn_checked_argmax_split(d->values, n, &d->split, d->scratch, capacity, s) ||
                b->copy(b->context, &h->split, &d->split, sizeof h->split, IFN_COPY_D2H, s) ||
                b->copy(b->context, h->scratch + capacity, d->scratch + capacity,
                        sizeof *h->scratch, IFN_COPY_D2H, s) ||
                b->copy(b->context, &h->index, &d->index, sizeof h->index, IFN_COPY_D2H, s) ||
                b->sync(b->context, s) || h->index != expected || h->split != expected ||
                h->scratch[capacity] != UINT_MAX)
                return 1;
        }
    }
    h->values[262143] = 4;
    if (b->copy(b->context, d->values, h->values, sizeof h->values, IFN_COPY_H2D, s) ||
        b->sync(b->context, s))
        return 1;
    for (unsigned run = 0; run < 3; ++run) {
        for (unsigned r = 0; r < 7; ++r) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < 128; ++i)
                if (run == 1
                        ? ifn_checked_argmax_split(d->values, 262144, &d->split, d->scratch, 256, s)
                        : ifn_checked_argmax(d->values, 262144, &d->index, s))
                    return 1;
            if (b->sync(b->context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            printf("%s us %.4f\n", run == 1 ? "split" : "argmax", (double)(end - start) / 128000.0);
        }
    }
    return 0;
}

int main(void) {
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    void *s = NULL, *storage = NULL;
    ifn_argmax_row *host = calloc(1, sizeof *host);
    int failed = !host || b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof *host) || ifn_trial(&b, s, storage, host);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    free(host);
    return failed;
}
