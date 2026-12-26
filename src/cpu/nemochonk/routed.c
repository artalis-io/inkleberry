/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "routed.h"
#include "cpu/operators.h"
#include "cpu/mxfp4.h"
#include <math.h>
#include <string.h>

ifn_status ifn_nano_route(const float logits[512], const uint8_t bias[2048], ifn_nano_routed *w) {
    if (!logits || !bias || !w)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < 512; i++)
        if (!isfinite(logits[i]))
            return IFN_FORMAT;
    float total;
    ifn_status status =
        ifn_cpu_route_sigmoid(bias, logits, 512, 10, w->scores, w->ranks, w->chosen, &total);
    if (status)
        return status;
    if (!(total > 0))
        return IFN_FORMAT;
    for (size_t j = 0; j < 10; j++)
        w->weights[j] = 3.16f * (w->scores[w->chosen[j]] / total);
    return IFN_OK;
}

static ifn_status ifn_nano_linear(const ifn_tensor_binding *w, const ifn_tensor_binding *s,
                                  const float *x, size_t cols, float *y, size_t rows) {
    if (!w->info || !s->info || w->info->bytes > SIZE_MAX || s->info->bytes > SIZE_MAX)
        return IFN_FORMAT;
    return ifn_cpu_mxfp4_linear(w->data, (size_t)w->info->bytes, s->data, (size_t)s->info->bytes, x,
                                cols, y, rows);
}

ifn_status ifn_nano_reduce(const ifn_nano_expert experts[10], const float latent[768],
                           ifn_nano_routed *w) {
    if (!experts || !latent || !w)
        return IFN_INVALID_ARGUMENT;
    memset(w->sum, 0, sizeof w->sum);
    for (size_t j = 0; j < 10; j++) {
        const ifn_nano_expert *e = experts + j;
        if (e->id != w->chosen[j])
            return IFN_FORMAT;
        ifn_status status = ifn_nano_linear(&e->w1, &e->s1, latent, 768, w->hidden, 4096);
        if (status)
            return status;
        for (size_t i = 0; i < 4096; i++) {
            float x = fmaxf(0, 16 * tanhf(w->hidden[i] / 16));
            w->hidden[i] = x * x;
        }
        status = ifn_nano_linear(&e->w2, &e->s2, w->hidden, 4096, w->individual[j], 768);
        if (status)
            return status;
        for (size_t d = 0; d < 768; d++) {
            w->sum[d] += w->weights[j] * w->individual[j][d];
            if (!isfinite(w->sum[d]))
                return IFN_FORMAT;
        }
    }
    return IFN_OK;
}
