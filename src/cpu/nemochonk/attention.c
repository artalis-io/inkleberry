/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "attention.h"
#include "projection.h"
#include "round.h"
#include "sparse.h"
#include "cpu/mxfp8_encode.h"

static ifn_status ifn_nano_layer_norm(const float *x, size_t width, const uint8_t *gain,
                                      const uint8_t *bias, float *out) {
    if (!gain || !bias)
        return IFN_INVALID_ARGUMENT;
    float mean = 0, variance = 0;
    for (size_t i = 0; i < width; i++)
        mean += x[i];
    mean /= (float)width;
    for (size_t i = 0; i < width; i++) {
        float delta = x[i] - mean;
        variance += delta * delta;
    }
    if (!isfinite(variance))
        return IFN_FORMAT;
    float inv = 1 / sqrtf(variance / (float)width + 1e-6f);
    for (size_t i = 0; i < width; i++) {
        float g, b;
        if (ifn_cpu_decode_bf16(gain + 2 * i, &g) || ifn_cpu_decode_bf16(bias + 2 * i, &b))
            return IFN_FORMAT;
        float value = (x[i] - mean) * inv * g + b;
        if (!isfinite(value))
            return IFN_FORMAT;
        out[i] = ifn_nano_round(value);
        if (!isfinite(out[i]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

static ifn_status ifn_nano_groups(float *x, size_t groups, float floor_amax) {
    for (size_t i = 0; i < groups; i++) {
        uint8_t scale;
        if (ifn_cpu_dynamic_fp8(x + 128 * i, 128, floor_amax, x + 128 * i, &scale))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

ifn_status ifn_nano_attend(const ifn_nano_attention *a, const float input[3072], size_t position,
                           const ifn_nano_cache *c, ifn_nano_query *w) {
    if (!a || !input || !c || !c->index || !c->keys || !c->values || !w || c->capacity > 8192)
        return IFN_INVALID_ARGUMENT;
    if (position >= c->capacity)
        return IFN_LIMIT;
    float *index = c->index + position * 128, *k = c->keys + position * 256,
          *v = c->values + position * 256;
    ifn_status status = ifn_nano_layer_norm(input, 3072, a->q_gain, a->q_bias, w->normalized);
    if (!status)
        status = ifn_nano_scaled_linear(&a->iq, w->normalized, 3072, w->iq, 512, w->scratch);
    if (!status)
        status = ifn_nano_project(ifn_cpu_bf16_dot, a->ik, 128, input, 3072, index);
    if (!status)
        status = ifn_nano_layer_norm(index, 128, a->k_gain, a->k_bias, index);
    if (!status)
        status = ifn_nano_project(ifn_cpu_bf16_dot, a->coeff, 4, input, 3072, w->coeff);
    if (!status)
        status = ifn_nano_scaled_linear(&a->q, input, 3072, w->q, 4096, w->scratch);
    if (!status)
        status = ifn_nano_scaled_linear(&a->k, input, 3072, k, 256, w->scratch);
    if (!status)
        status = ifn_nano_scaled_linear(&a->v, input, 3072, v, 256, w->scratch);
    if (status)
        return status;
    if (ifn_nano_groups(w->iq, 4, 1e-10f) || ifn_nano_groups(index, 1, 1e-10f) ||
        ifn_nano_groups(k, 2, 0) || ifn_nano_groups(v, 2, 0))
        return IFN_FORMAT;
    status = ifn_nano_sparse(position + 1, c->index, w->iq, w->coeff, c->keys, c->values, w->q,
                             w->scores, w->ids, w->attended);
    if (status)
        return status;
    for (size_t i = 0; i < 4096; i++)
        w->attended[i] = ifn_nano_round(w->attended[i]);
    return ifn_nano_scaled_linear(&a->o, w->attended, 4096, w->output, 3072, w->scratch);
}
