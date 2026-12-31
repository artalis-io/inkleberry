/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "gdp_weights.h"
#include "engine/ordered/residual.h"

#if !defined(IFN_MX8_GDP_CONTROL) && !defined(IFN_BAND_GDP_CONTROL)
ifn_status ifn_nano_upload_gdp_matrices(const ifn_device_backend *b, void *stream,
                                        const ifn_nano_gdp *g, ifn_nano_gdp_matrices *d,
                                        size_t bytes) {
    if (!b || !b->copy || !stream || !g || !d || bytes != sizeof *d ||
        (uintptr_t)d % _Alignof(ifn_nano_gdp_matrices) || !g->q || !g->k || !g->v || !g->gate ||
        !g->decay || !g->beta || !g->out)
        return IFN_INVALID_ARGUMENT;

    const struct {
        const void *src;
        void *dst;
        size_t bytes;
    } transfers[] = {{g->q, d->q, sizeof d->q},
                     {g->k, d->k, sizeof d->k},
                     {g->v, d->v, sizeof d->v},
                     {g->gate, d->gate, sizeof d->gate},
                     {g->decay, d->decay, sizeof d->decay},
                     {g->beta, d->beta, sizeof d->beta},
                     {g->out, d->out, sizeof d->out}};

    for (size_t i = 0; i < sizeof transfers / sizeof *transfers; ++i)
        if (b->copy(b->context, transfers[i].dst, transfers[i].src, transfers[i].bytes,
                    IFN_COPY_H2D, stream))
            return IFN_GPU_ERROR;
    return IFN_OK;
}

#endif

ifn_status ifn_nano_upload_gdp_coefficients(const ifn_device_backend *b, void *s,
                                            const ifn_nano_gdp *g, uint16_t *scratch,
                                            size_t elements, ifn_gdp_coefficients *w) {
    if (!b || !b->copy || !s || !g || !scratch || !w || !g->q_taps || !g->k_taps || !g->v_taps ||
        !g->a_log || !g->dt || !g->gain)
        return IFN_INVALID_ARGUMENT;
    if (elements < 9216 * 4)
        return IFN_LIMIT;

    const struct {
        const uint8_t *src;
        float *dst;
        unsigned count;
    } rows[] = {{g->q_taps, w->taps[0], 3072 * 4},
                {g->k_taps, w->taps[3072], 9216 * 4},
                {g->v_taps, w->taps[12288], 4608 * 4},
                {g->a_log, w->a_log, 24},
                {g->dt, w->bias, 24},
                {g->gain, w->gain, 1536}};

    for (size_t i = 0; i < sizeof rows / sizeof *rows; i++) {
        if (b->copy(b->context, scratch, rows[i].src, rows[i].count * sizeof(uint16_t),
                    IFN_COPY_H2D, s) ||
            ifn_checked_broadcast(scratch, rows[i].count, 1, rows[i].dst, s))
            return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
