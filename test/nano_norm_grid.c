/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Guarded single-row controls. CPU arithmetic is outside the timing loop. */
#include "cpu/nemochonk/round.h"
#include "engine/device_cuda.h"
#include "engine/ordered/residual.h"
#include "platform/host_clock.h"
#include <stdbool.h>
#include <stdio.h>

typedef struct {
    float x[3073], y[3073];
    uint16_t gain[3073], bias[3073];
} ifn_norm_rows;

static int ifn_launch_norm(ifn_norm_rows *d, unsigned n, bool centered, bool inplace, void *s) {
    float *out = inplace ? d->x : d->y;
    return centered ? ifn_checked_layer_norm(d->x, d->gain, d->bias, n, 1e-6f, out, s)
                    : ifn_checked_rms(d->x, d->gain, n, 1e-5f, out, s);
}

static int ifn_test_norm(ifn_device_backend *b, void *s, ifn_norm_rows *d, unsigned n,
                         bool centered) {
    ifn_norm_rows h = {0};
    float expected[3073];
    for (unsigned trial = 0; trial < 12; ++trial) {
        float mean = 0, sum = 0;
        for (unsigned i = 0; i < n; ++i) {
            h.gain[i] = i % 2 ? 0x3fc0 : 0xbf00;
            h.bias[i] = 0x3e00;
            float v = (float)((int)((i * 193u + trial * 47u) % 521u) - 260) / 128;
            h.x[i] = trial < 2 ? 0 : (trial < 4 ? 128 + v / 64 : v);
            mean += h.x[i];
        }
        mean = centered ? mean / (float)n : 0;
        for (unsigned i = 0; i < n; ++i) {
            float delta = h.x[i] - mean;
            sum += delta * delta;
        }
        float inv = 1 / sqrtf(sum / (float)n + (centered ? 1e-6f : 1e-5f));
        for (unsigned i = 0; i < n; ++i) {
            float v = (h.x[i] - mean) * inv * (i % 2 ? 1.5f : -0.5f);
            expected[i] = ifn_nano_round(centered ? v + 0.125f : v);
        }
        bool inplace = !(trial % 2);
        if (b->copy(b->context, d, &h, sizeof h, IFN_COPY_H2D, s) ||
            ifn_launch_norm(d, n, centered, inplace, s) ||
            b->copy(b->context, h.y, inplace ? d->x : d->y, n * sizeof(float), IFN_COPY_D2H, s) ||
            b->sync(b->context, s) || memcmp(h.y, expected, n * sizeof(float))) {
            (void)b->sync(b->context, s);
            fprintf(stderr, "norm failure width %u centered %d trial %u\n", n, centered, trial);
            return 1;
        }
    }
    if (n == 3072 || n == 768 || n == 128) {
        printf("%s %u us", centered ? "layer" : "rms", n);
        for (unsigned r = 0; r < 7; ++r) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < 512; ++i)
                if (ifn_launch_norm(d, n, centered, false, s))
                    return 1;
            if (b->sync(b->context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            printf(" %.4f", (double)(end - start) / 512000.0);
        }
        puts("");
    }
    return 0;
}

int main(void) {
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    void *s = NULL, *storage = NULL;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof(ifn_norm_rows));
    const unsigned widths[] = {1, 63, 64, 127, 128, 129, 768, 3071, 3072, 3073};
    for (size_t i = 0; !failed && i < sizeof widths / sizeof *widths; ++i)
        failed = ifn_test_norm(&b, s, storage, widths[i], false) ||
                 ifn_test_norm(&b, s, storage, widths[i], true);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
