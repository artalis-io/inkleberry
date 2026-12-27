/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Link the C engine against failing launch stubs. No device access. */
#include "engine/nemochonk/gdp_step.h"
#include "engine/ordered/checked.h"
#include <stdlib.h>

typedef struct {
    unsigned calls, fail;
    const void *current;
    void *next;
    bool bad;
} ifn_launch_probe;

int ifn_checked_bf16_project(const void *w, size_t bytes, const float *x, size_t cols, float *y,
                             size_t rows, void *stream) {
    ifn_launch_probe *p = stream;
    if (!w || !x || !y || bytes != rows * cols * 2 || p->calls == 6)
        p->bad = true;
    return ++p->calls == p->fail;
}

int ifn_checked_gdp(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                    const ifn_gdp_state *current, ifn_gdp_state *next, ifn_gdp_result *y,
                    void *stream) {
    ifn_launch_probe *p = stream;
    if (!w || !x || !y || p->calls != 6 || current != p->current || next != p->next)
        p->bad = true;
    return ++p->calls == p->fail;
}

typedef struct {
    ifn_nano_gdp_matrices matrices;
    ifn_gdp_coefficients weights;
    ifn_gdp_input x;
    ifn_gdp_result y;
    float input[3072], output[3072];
} ifn_launch_storage;

static int ifn_trial(ifn_nano_device_history *h, ifn_launch_storage *d) {
    ifn_launch_probe probe = {0};
    h->stream = &probe;
    unsigned char *base = h->base;
    for (size_t t = 0; t < 2; t++) {
        h->position = t;
        probe.current = base + (32 * t + 31) * sizeof(ifn_gdp_state);
        probe.next = base + (32 * (1 - t) + 31) * sizeof(ifn_gdp_state);
        for (unsigned fail = 0; fail <= 8; ++fail) {
            probe.calls = 0;
            probe.fail = fail;
            h->ready = true;
            ifn_status status = ifn_nano_gdp_step(h, 31, &d->matrices, &d->weights, d->input, &d->x,
                                                  &d->y, d->output);
            if (probe.bad || h->position != t || probe.calls != (fail ? fail : 8) ||
                h->ready != (fail == 0) || status != (fail ? IFN_GPU_ERROR : IFN_OK))
                return 1;
            if (fail && (ifn_nano_gdp_step(h, 31, &d->matrices, &d->weights, d->input, &d->x, &d->y,
                                           d->output) != IFN_INVALID_ARGUMENT ||
                         probe.calls != fail))
                return 1;
        }
    }
    return 0;
}

int main(void) {
    ifn_nano_device_history h = {0};
    if (ifn_nano_plan_history(2, SIZE_MAX, &h.plan))
        return 1;
    /* Reserve the real spans for pointer arithmetic. Stubs never read weights. */
    h.base = malloc(h.plan.bytes);
    ifn_launch_storage *d = malloc(sizeof *d);
    int failed = !d || !h.base || ifn_trial(&h, d);
    free(d);
    free(h.base);
    return failed;
}
