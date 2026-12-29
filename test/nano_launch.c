/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Link the C engine against failing launch stubs. No device access. */
#include "engine/nemochonk/gdp_step.h"
#include "engine/ordered/checked.h"
#include "engine/nemochonk/sparse_step.h"
#include <stdlib.h>
#include <string.h>

#ifdef IFN_GDP_JOIN_CONTROL
#define IFN_INPUT_LAUNCHES 1u
#else
#define IFN_INPUT_LAUNCHES 6u
#endif

typedef struct {
    unsigned calls, fail;
    const void *current;
    void *next;
    bool bad;
} ifn_launch_probe;

int ifn_checked_bf16_project(const void *w, size_t bytes, const float *x, size_t cols, float *y,
                             size_t rows, void *stream) {
    ifn_launch_probe *p = stream;
    if (!w || !x || !y || bytes != rows * cols * 2 || p->calls == IFN_INPUT_LAUNCHES)
        p->bad = true;
#ifdef IFN_GDP_JOIN_CONTROL
    if ((!p->calls && (rows != 18528 || cols != 3072)) ||
        (p->calls && (rows != 3072 || cols != 1536)))
        p->bad = true;
#endif
    return ++p->calls == p->fail;
}

int ifn_checked_gdp(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                    const ifn_gdp_state *current, ifn_gdp_state *next, ifn_gdp_result *y,
                    void *stream) {
    ifn_launch_probe *p = stream;
    if (!w || !x || !y || p->calls != IFN_INPUT_LAUNCHES || current != p->current ||
        next != p->next)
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

static int ifn_trial(ifn_nano_device_history h, ifn_launch_storage *d) {
    ifn_launch_probe probe = {0};
    h.stream = &probe;
    unsigned char *base = h.base;
    for (size_t t = 0; t < 2; t++) {
        h.position = t;
        probe.current = base + (32 * t + 31) * sizeof(ifn_gdp_state);
        probe.next = base + (32 * (1 - t) + 31) * sizeof(ifn_gdp_state);
        for (unsigned fail = 0; fail <= IFN_INPUT_LAUNCHES + 2; ++fail) {
            probe.calls = 0;
            probe.fail = fail;
            h.ready = true;
            ifn_status status = ifn_nano_gdp_step(&h, 31, &d->matrices, &d->weights, d->input,
                                                  &d->x, &d->y, d->output);
            const ifn_status expected_status = fail ? IFN_GPU_ERROR : IFN_OK;
            if (probe.bad || h.position != t ||
                probe.calls != (fail ? fail : IFN_INPUT_LAUNCHES + 2) || h.ready != (fail == 0) ||
                status != expected_status)
                return 1;
            if (fail && (ifn_nano_gdp_step(&h, 31, &d->matrices, &d->weights, d->input, &d->x,
                                           &d->y, d->output) != IFN_INVALID_ARGUMENT ||
                         probe.calls != fail))
                return 1;
        }
    }
    return 0;
}

static int ifn_copy_row(void *ctx, void *dst, const void *src, size_t n, int kind, void *stream) {
    ifn_launch_probe *p = stream;
    if (ctx != p || kind != IFN_COPY_D2D || n != (p->calls ? 256u : 128u) * sizeof(float))
        p->bad = true;
    if (++p->calls == p->fail || p->bad)
        return 1;
    memcpy(dst, src, n);
    return 0;
}

int ifn_checked_sparse(unsigned visible, const float *index, const float *iq, const float *weights,
                       const float *keys, const float *values, const float *q,
                       ifn_sparse_work *work, float *out, void *stream) {
    ifn_launch_probe *p = stream;
    if (!iq || !weights || !q || !work || !out || visible != 2 || index[128] != 3 ||
        keys[256] != 5 || values[256] != 7 || p->calls != 3)
        p->bad = true;
    return ++p->calls == p->fail;
}

static int ifn_sparse_trial(ifn_nano_device_history h) {
    ifn_launch_probe probe = {0};
    h.stream = &probe;
    h.memory.context = &probe;
    h.memory.copy = ifn_copy_row;
    h.position = 1;
    float index[128] = {3}, key[256] = {5}, value[256] = {7};
    float iq[512] = {0}, weights[4] = {0}, query[4096] = {0}, out[4096];
    ifn_sparse_work work;
    for (unsigned fail = 0; fail <= 4; ++fail) {
        h.ready = true;
        h.staged_rows = 0;
        probe.fail = fail;
        probe.calls = 0;
        ifn_status status = ifn_nano_stage_row(&h, 7, index, key, value);
        if (ifn_nano_sparse_step(&h, 0, iq, weights, query, &work, out) != IFN_INVALID_ARGUMENT)
            return 1;
        ifn_status run = ifn_nano_sparse_step(&h, 7, iq, weights, query, &work, out);
        bool copy_failed = fail && fail <= 3;
        const ifn_status expected_copy = copy_failed ? IFN_GPU_ERROR : IFN_OK;
        const ifn_status expected_run = copy_failed ? IFN_INVALID_ARGUMENT
                                        : fail      ? IFN_GPU_ERROR
                                                    : IFN_OK;
        if (status != expected_copy || run != expected_run || probe.bad ||
            probe.calls != (fail ? fail : 4) || h.position != 1 || h.ready != (fail == 0) ||
            h.staged_rows != (copy_failed ? 0u : 128u))
            return 1;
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
    int failed = !d || !h.base || ifn_trial(h, d) || ifn_sparse_trial(h);
    free(d);
    free(h.base);
    return failed;
}
