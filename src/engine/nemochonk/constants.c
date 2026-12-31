/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "forward.h"
#include "engine/ordered/residual.h"
#include "engine/ordered/scaled.h"

/* This translation unit belongs only to fully resident images. All
 * destinations are unpublished device spans until preparation succeeds. */
static ifn_status ifn_nano_prepare_connection(ifn_nano_device_history *h,
                                              const ifn_nano_connection *c,
                                              ifn_nano_residual_scratch *dst, bool writer) {
    if (!c->read || !c->norm || (writer && (!c->write || !c->retention)))
        return IFN_FORMAT;
    const ifn_device_backend *b = &h->memory;
    void *s = h->stream;
    if (b->copy(b->context, dst->row, c->norm, sizeof dst->row, IFN_COPY_H2D, s) ||
        b->copy(b->context, dst->read, c->read, sizeof dst->read, IFN_COPY_H2D, s))
        return IFN_GPU_ERROR;
#ifdef IFN_PREPARED_READ_CONTROL
    if (ifn_checked_prepare_read(dst->read, sizeof dst->read / sizeof *dst->read, s))
        return IFN_GPU_ERROR;
#endif
    if (writer &&
        (b->copy(b->context, dst->write, c->write, sizeof dst->write, IFN_COPY_H2D, s) ||
         b->copy(b->context, dst->retention, c->retention, sizeof dst->retention, IFN_COPY_H2D, s)))
        return IFN_GPU_ERROR;
    return IFN_OK;
}

static ifn_status ifn_nano_prepare_sparse(ifn_nano_device_history *h, const ifn_nano_attention *a,
                                          ifn_nano_attention_source *d, ifn_nano_scaled_scratch *w,
                                          unsigned *invalid) {
    const struct {
        const uint8_t *src;
        void *dst;
        size_t bytes;
    } raw[] = {{a->q_gain, d->q_gain, sizeof d->q_gain},
               {a->q_bias, d->q_bias, sizeof d->q_bias},
               {a->k_gain, d->k_gain, sizeof d->k_gain},
               {a->k_bias, d->k_bias, sizeof d->k_bias},
               {a->ik, d->ik, sizeof d->ik},
               {a->coeff, d->coeff, sizeof d->coeff}};

    const struct {
        const ifn_nano_scaled *src;
        uint8_t *dst;
        size_t bytes, cols, rows;
    } packed[] = {{&a->q, d->q, sizeof d->q, 3072, 4096},
                  {&a->k, d->k, sizeof d->k, 3072, 256},
                  {&a->v, d->v, sizeof d->v, 3072, 256},
                  {&a->o, d->o, sizeof d->o, 4096, 3072},
                  {&a->iq, d->iq, sizeof d->iq, 3072, 512}};

    for (size_t i = 0; i < sizeof raw / sizeof *raw; ++i) {
        if (!raw[i].src)
            return IFN_FORMAT;
        if (h->memory.copy(h->memory.context, raw[i].dst, raw[i].src, raw[i].bytes, IFN_COPY_H2D,
                           h->stream))
            return IFN_GPU_ERROR;
    }
    for (size_t i = 0; i < sizeof packed / sizeof *packed; ++i) {
        ifn_status status =
            ifn_nano_prepare_scaled(h, packed[i].src, packed[i].cols, packed[i].rows, w,
                                    packed[i].dst, packed[i].bytes, invalid);
        if (status)
            return status;
    }
    return IFN_OK;
}

ifn_status ifn_nano_prepare_constants(ifn_nano_device_history *h, const ifn_nano_text *text,
                                      ifn_nano_device_work *work, unsigned *invalid) {
    if (!h || !h->ready || !h->memory.copy || !h->stream || !text || !text->embedding || !work ||
        !invalid)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_constants *d = ifn_nano_constants_at(work);
    if (h->memory.copy(h->memory.context, d->embedding, text->embedding, sizeof d->embedding,
                       IFN_COPY_H2D, h->stream))
        return IFN_GPU_ERROR;
    ifn_status status = ifn_nano_prepare_connection(h, &text->readout, &d->readout, false);
    size_t g = 0, s = 0;
    for (size_t i = 0; !status && i < sizeof text->blocks / sizeof *text->blocks; ++i) {
        const ifn_nano_block *b = text->blocks + i;
        size_t layer = b->layer;
        if (layer >= sizeof d->attention / sizeof *d->attention ||
            (i && layer <= text->blocks[i - 1].layer))
            return IFN_FORMAT;
        status = ifn_nano_prepare_connection(h, &b->attention, &d->attention[layer], true);
        if (!status && b->ffn)
            status = ifn_nano_prepare_connection(h, &b->feed, &d->feed[layer], true);
#ifdef IFN_MX8_WRITE_CONTROL
        if (!status && b->ffn &&
            ifn_checked_write_factors(d->feed[layer].write, d->feed[layer].retention,
                                      d->feed_factors[layer], h->stream))
            status = IFN_GPU_ERROR;
#endif
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
#ifdef IFN_PREPARED_READ_CONTROL
        if (!status && b->mixer == 'M' && g < 32 &&
            ifn_checked_write_factors(d->attention[layer].write, d->attention[layer].retention,
                                      d->gdp_factors[g], h->stream))
            status = IFN_GPU_ERROR;
#endif
        if (!status && b->mixer == '*' && s < 8 &&
            ifn_checked_write_factors(d->attention[layer].write, d->attention[layer].retention,
                                      d->sparse_factors[s], h->stream))
            status = IFN_GPU_ERROR;
#endif
        if (!status && b->ffn == 'E')
            status =
                ifn_nano_prepare_connection(h, &b->router.shortcut, &d->shortcut[layer], false);
        if (status)
            break;
        if (b->mixer == 'M' && g < 32)
            status = ifn_nano_upload_gdp_coefficients(
                &h->memory, h->stream, &b->gdp, work->scaled.source,
                sizeof work->scaled.source / sizeof(uint16_t), &d->coefficients[g++]);
        else if (b->mixer == '*' && s < 8)
            status =
                ifn_nano_prepare_sparse(h, &b->sparse, &d->sparse[s++], &work->scaled, invalid);
        else
            return IFN_FORMAT;
    }
    if (!status && (g != 32 || s != 8))
        return IFN_FORMAT;
    return status;
}
