/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "residual_step.h"
#include "engine/ordered/residual.h"

static int ifn_nano_stage_vector(ifn_nano_device_history *h, uint16_t *dst, const uint8_t *src,
                                 size_t bytes) {
    return h->memory.copy(h->memory.context, dst, src, bytes, IFN_COPY_H2D, h->stream);
}

ifn_status ifn_nano_device_embed(ifn_nano_device_history *h, const ifn_nano_text *text,
                                 uint32_t token, ifn_nano_residual_scratch *w,
                                 ifn_nano_device_rows *rows) {
    if (!h || !h->ready || !h->memory.copy || !text || !text->embedding || token >= 262144 || !w ||
        !rows)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    if (ifn_nano_stage_vector(h, w->row, text->embedding + token * sizeof w->row, sizeof w->row) ||
        ifn_checked_broadcast(w->row, 3072, 3, rows->data, h->stream)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

ifn_status ifn_nano_device_read(ifn_nano_device_history *h, const ifn_nano_connection *c,
                                ifn_nano_residual_scratch *w, const ifn_nano_device_rows *rows,
                                float *out) {
    if (!h || !h->ready || !h->memory.copy || !c || !c->read || !c->norm || !w || !rows || !out)
        return IFN_INVALID_ARGUMENT;
#ifndef IFN_NANO_ALL_WEIGHTS
    if (ifn_nano_stage_vector(h, w->read, c->read, sizeof w->read) ||
        ifn_nano_stage_vector(h, w->row, c->norm, sizeof w->row)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#endif
#ifdef IFN_MIX_RMS_CONTROL
    int failed = ifn_checked_mix_rms(rows->data, w->read, w->row, 3072, 3, 1e-5f, out, h->stream);
#else
    int failed = ifn_checked_stream_mix(rows->data, w->read, 3072, 3, out, h->stream) ||
                 ifn_checked_rms(out, w->row, 3072, 1e-5f, out, h->stream);
#endif
    if (failed) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

ifn_status ifn_nano_device_write(ifn_nano_device_history *h, const ifn_nano_connection *c,
                                 ifn_nano_residual_scratch *w, const ifn_nano_device_rows *rows,
                                 const float *update, const float *extra,
                                 ifn_nano_device_rows *out) {
    if (!h || !h->ready || !h->memory.copy || !c || !c->write || !c->retention || !w || !rows ||
        !update || !out)
        return IFN_INVALID_ARGUMENT;
#ifndef IFN_NANO_ALL_WEIGHTS
    if (ifn_nano_stage_vector(h, w->write, c->write, sizeof w->write) ||
        ifn_nano_stage_vector(h, w->retention, c->retention, sizeof w->retention)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#endif
    if (ifn_checked_stream_write(rows->data, update, extra, w->write, w->retention, 3072, 3,
                                 out->data, h->stream)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
