/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "forward.h"
#include "engine/ordered/checked.h"
#include "engine/ordered/experts.h"
#include "engine/ordered/residual.h"

static ifn_status ifn_nano_device_recur(ifn_nano_device_history *h, const ifn_nano_block *b,
                                        size_t mixer, ifn_nano_device_work *d) {
    const ifn_nano_gdp *g = &b->gdp;
#ifdef IFN_NANO_RESIDENT_GDP
    const ifn_nano_gdp_matrices *matrices = ifn_nano_gdp_bank(d) + mixer;
    ifn_status status = IFN_OK;
#else
    ifn_nano_gdp_matrices *matrices = &d->matrices;
    ifn_status status =
        ifn_nano_upload_gdp_matrices(&h->memory, h->stream, g, matrices, sizeof *matrices);
#endif
#ifdef IFN_NANO_ALL_WEIGHTS
    (void)g;
    const ifn_gdp_coefficients *coefficients = &ifn_nano_constants_at(d)->coefficients[mixer];
#else
    const ifn_gdp_coefficients *coefficients = &d->coefficients;
    if (!status)
        status = ifn_nano_upload_gdp_coefficients(&h->memory, h->stream, g, d->scaled.source,
                                                  sizeof d->scaled.source / sizeof(uint16_t),
                                                  &d->coefficients);
#endif
#ifdef IFN_BAND_WRITE_CONTROL
    ifn_nano_gdp_target target = {
        d->update,
        d->rows.data,
        ifn_nano_constants_at(d)->gdp_factors[mixer],
        b->ffn ? d->mixed.data : d->rows.data,
#ifdef IFN_FINITE_WRITE_CONTROL
        &d->invalid,
#endif
    };
#else
    ifn_nano_gdp_target target = d->update;
#endif
    if (!status)
        status = ifn_nano_gdp_step(h, mixer, matrices, coefficients, d->input, &d->projected,
                                   &d->recurrent, target);
    return status;
}

static ifn_status ifn_nano_device_shortcut(ifn_nano_device_history *h,
                                           const ifn_nano_checkpoint *owner,
                                           const ifn_nano_block *b, ifn_nano_device_work *d,
                                           ifn_nano_device_status *host, bool (*cancel)(void *),
                                           void *context) {
    const ifn_nano_router *r = &b->router;
    if (!r->norm || !r->up)
        return IFN_INVALID_ARGUMENT;
    const ifn_device_backend *mem = &h->memory;
#ifdef IFN_ROUTE_FORK_CONTROL
    void *s = host->route_branch.stream;
#else
    void *s = h->stream;
#endif
#ifdef IFN_NANO_RESIDENT_ROUTE
    (void)owner;
    if (b->layer >= sizeof host->routes.block / sizeof *host->routes.block ||
        !host->routes.block[b->layer])
        return IFN_FORMAT;
    const ifn_nano_route_source *source = host->routes.block[b->layer];
#else
    const ifn_nano_route_source *source = owner;
#endif
#ifdef IFN_MIX_PAIR_CONTROL
    /* The attention read already produced this layer's pre-mixer shortcut. */
    ifn_status status = IFN_OK;
#else
#ifdef IFN_NANO_ALL_WEIGHTS
    ifn_nano_residual_scratch *shortcut = &ifn_nano_constants_at(d)->shortcut[b->layer];
#else
    ifn_nano_residual_scratch *shortcut = &d->residual;
#endif
    ifn_status status = ifn_nano_device_read(h, &r->shortcut, shortcut, &d->rows, d->shortcut);
#endif
#ifdef IFN_MX4_INDEXED_CONTROL
    ifn_nano_route_status *result = &d->invalid;
#else
    ifn_nano_route_status *result = &host->route;
#endif
    if (!status)
        status = ifn_nano_route_step(mem, s, source, b, d->shortcut, &d->experts, result, cancel,
                                     context);
    if (status)
        return status;
    size_t bytes = 3072u * 768 * sizeof(uint16_t);
#ifdef IFN_NANO_RESIDENT_ROUTE
#ifdef IFN_WEIGHTED_RMS_CONTROL
    if (ifn_checked_weighted_rms(d->experts.rows, d->experts.work.weights, d->experts.sum,
                                 source->norm, d->normalized, s))
#else
    if (ifn_checked_rms(d->experts.sum, source->norm, 768, 1e-5f, d->normalized, s))
#endif
        return IFN_GPU_ERROR;
    if (ifn_checked_bf16_project(source->up, bytes, d->normalized, 768, d->routed, 3072, s))
        return IFN_GPU_ERROR;
#else
    if (mem->copy(mem->context, d->residual.row, r->norm, 768 * sizeof(uint16_t), IFN_COPY_H2D,
                  s) ||
        ifn_checked_rms(d->experts.sum, d->residual.row, 768, 1e-5f, d->normalized, s) ||
        mem->copy(mem->context, d->scaled.source, r->up, bytes, IFN_COPY_H2D, s) ||
        ifn_checked_bf16_project(d->scaled.source, bytes, d->normalized, 768, d->routed, 3072, s))
        return IFN_GPU_ERROR;
#endif
    return IFN_OK;
}

static ifn_status ifn_nano_device_feed(ifn_nano_device_history *h, const ifn_nano_checkpoint *owner,
                                       const ifn_nano_block *b, const float *update,
                                       ifn_nano_device_work *d, ifn_nano_device_status *host,
                                       bool (*cancel)(void *), void *context) {
#ifdef IFN_PREPARED_READ_CONTROL
    /* Both mixers have already written their destination on the main stream. */
    (void)update;
    if (!b->ffn)
        return IFN_OK;
    ifn_nano_residual_scratch *feed = &ifn_nano_constants_at(d)->feed[b->layer];
    ifn_status status = IFN_OK;
#else
#ifdef IFN_NANO_ALL_WEIGHTS
    ifn_nano_residual_scratch *attention = &ifn_nano_constants_at(d)->attention[b->layer];
    ifn_nano_residual_scratch *feed = &ifn_nano_constants_at(d)->feed[b->layer];
#else
    ifn_nano_residual_scratch *attention = &d->residual, *feed = &d->residual;
#endif
    if (!b->ffn)
        return ifn_nano_device_write(h, &b->attention, attention, &d->rows, update, NULL, &d->rows);
    ifn_status status = IFN_OK;
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
    /* The sparse projection already published mixed on the main stream. */
    if (b->mixer != '*')
#endif
        status =
            ifn_nano_device_write(h, &b->attention, attention, &d->rows, update, NULL, &d->mixed);
#endif
    /* Route from the pre-mixer streams. Only the shared branch reads mixed. */
    bool moe = b->ffn == 'E';
    if (!status && moe)
        status = ifn_nano_device_shortcut(h, owner, b, d, host, cancel, context);
    if (!status)
        status = ifn_nano_device_read(h, &b->feed, feed, &d->mixed, d->feed);
#ifdef IFN_MX8_WRITE_CONTROL
    ifn_nano_output_matrix down = {0};
    if (!status)
        status = ifn_nano_feed_up(h, b, d->feed, &d->dense, &d->scaled, &host->feed, &down);
#else
    if (!status)
#ifdef IFN_NANO_RESIDENT_FEED
        status = ifn_nano_device_feed_pair(h, b, d->feed, &d->dense, &d->scaled, &host->feed);
#else
        status = ifn_nano_device_dense(h, b, d->feed, &d->dense, &d->scaled, &host->invalid);
#endif
#endif
#ifdef IFN_ROUTE_FORK_CONTROL
    /* Shared feed and routing consume different rows. Only the writer needs both. */
    if (!status && moe && ifn_ordered_branch_join(&host->route_branch, &h->memory, h->stream))
        return IFN_GPU_ERROR;
#endif
#ifdef IFN_MX8_WRITE_CONTROL
    if (!status)
        status = ifn_nano_project_write(h, &down, d->dense.hidden, d->dense.shared, &d->scaled,
                                        d->mixed.data, moe ? d->routed : NULL,
                                        ifn_nano_constants_at(d)->feed_factors[b->layer],
#ifdef IFN_FINITE_WRITE_CONTROL
                                        &d->invalid,
#endif
                                        d->rows.data);
#else
    if (!status)
        status = ifn_nano_device_write(h, &b->feed, feed, &d->mixed, d->dense.shared,
                                       moe ? d->routed : NULL, &d->rows);
#endif
    return status;
}

ifn_status ifn_nano_device_block(ifn_nano_device_history *h, const ifn_nano_checkpoint *owner,
                                 const ifn_nano_block *b, size_t mixer, ifn_nano_device_work *d,
                                 ifn_nano_device_status *host, bool (*cancel)(void *),
                                 void *context) {
    if (!h || !h->ready || !owner || !b || !d || !host)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
#ifdef IFN_NANO_ALL_WEIGHTS
    if (b->layer >= 72)
        return IFN_FORMAT;
    ifn_nano_residual_scratch *attention = &ifn_nano_constants_at(d)->attention[b->layer];
#else
    ifn_nano_residual_scratch *attention = &d->residual;
#endif
    ifn_status status;
#ifdef IFN_MIX_PAIR_CONTROL
#if !defined(IFN_NANO_ALL_WEIGHTS) || !defined(IFN_MIX_RMS_CONTROL)
#error "Paired reads require resident gains and the ordered mix operator"
#endif
    if (b->ffn == 'E') {
        const ifn_nano_connection *c = &b->router.shortcut;
        if (!h->memory.copy || !b->attention.read || !b->attention.norm || !c->read || !c->norm)
            return IFN_INVALID_ARGUMENT;
        const ifn_nano_residual_scratch *shortcut = &ifn_nano_constants_at(d)->shortcut[b->layer];
        if (ifn_checked_mix_rms_pair(d->rows.data, attention->read, attention->row, d->input,
                                     shortcut->read, shortcut->row, d->shortcut, 3072, 3, 1e-5f,
                                     h->stream)) {
            h->ready = false;
            return IFN_GPU_ERROR;
        }
        status = IFN_OK;
    } else
#endif
        status = ifn_nano_device_read(h, &b->attention, attention, &d->rows, d->input);
    if (status)
        return status;
#ifdef IFN_ROUTE_FORK_CONTROL
    /* Queue the dependency before the mixer. Keep the existing host-side
     * submission and cancellation order. Only the atomic failure flag is shared. */
    if (b->ffn == 'E' && ifn_ordered_branch_fork(&host->route_branch, &h->memory, h->stream))
        return IFN_GPU_ERROR;
#endif
    const float *update;
    if (b->mixer == 'M' && mixer < 32) {
        status = ifn_nano_device_recur(h, b, mixer, d);
        update = d->update;
#if defined(IFN_PREPARED_READ_CONTROL) && !defined(IFN_BAND_WRITE_CONTROL)
        if (!status && ifn_checked_prepared_write(d->rows.data, update,
                                                  ifn_nano_constants_at(d)->gdp_factors[mixer],
                                                  b->ffn ? d->mixed.data : d->rows.data, h->stream))
            status = IFN_GPU_ERROR;
#endif
    } else if (b->mixer == '*' && mixer < 8) {
#ifdef IFN_NANO_ALL_WEIGHTS
        const ifn_nano_attention_source *sparse = &ifn_nano_constants_at(d)->sparse[mixer];
#else
        const ifn_nano_attention_source *sparse = &b->sparse;
#endif
#ifdef IFN_SPARSE_STATUS_CONTROL
        ifn_nano_attention_status *result = &d->invalid;
#else
        ifn_nano_attention_status *result = &host->attention;
#endif
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
        if (b->ffn != 'E')
            return IFN_FORMAT;
        status = ifn_nano_device_attention(
            h, mixer, sparse, d->input, &d->attention, &d->scaled, d->rows.data,
            ifn_nano_constants_at(d)->sparse_factors[mixer], d->mixed.data, result);
#else
        status = ifn_nano_device_attention(h, mixer, sparse, d->input, &d->attention, &d->scaled,
                                           result);
#endif
        update = d->attention.output;
    } else
        return IFN_FORMAT;
    if (!status)
        status = ifn_nano_device_feed(h, owner, b, update, d, host, cancel, context);
#ifndef IFN_FINITE_WRITE_CONTROL
    if (!status && ifn_checked_finite(d->rows.data, 3 * 3072, &d->invalid, h->stream))
        status = IFN_GPU_ERROR;
#endif
    if (status == IFN_GPU_ERROR)
        h->ready = false;
    return status;
}
