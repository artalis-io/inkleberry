/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "gdp_weights.h"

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
