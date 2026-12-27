/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "residual.h"
#include "round.h"
#include "cpu/operators.h"
#include <math.h>

ifn_status ifn_nano_embed(const ifn_nano_text *text, uint32_t token, ifn_nano_streams *out) {
    if (!text || !text->embedding || !out || token >= 262144)
        return IFN_INVALID_ARGUMENT;
    const uint8_t *row = text->embedding + (size_t)token * 3072 * 2;
    for (size_t d = 0; d < 3072; d++) {
        if (ifn_cpu_decode_bf16(row + 2 * d, &out->x[0][d]))
            return IFN_FORMAT;
    }
    for (size_t s = 1; s < 3; s++)
        memcpy(out->x[s], out->x[0], sizeof out->x[0]);
    return IFN_OK;
}

ifn_status ifn_nano_norm(const float *x, const uint8_t *gain, size_t width, float *out) {
    if (!x || !gain || !out || !width || width > 3072)
        return IFN_INVALID_ARGUMENT;
    float sum = ifn_cpu_dot(x, x, width);
    if (!isfinite(sum))
        return IFN_FORMAT;
    float inv = 1 / sqrtf(sum / (float)width + 1e-5f);
    for (size_t d = 0; d < width; d++) {
        float w;
        if (ifn_cpu_decode_bf16(gain + 2 * d, &w))
            return IFN_FORMAT;
        out[d] = ifn_nano_round(x[d] * inv * w);
        if (!isfinite(out[d]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

ifn_status ifn_nano_read(const ifn_nano_connection *c, const ifn_nano_streams *src,
                         float out[3072]) {
    if (!src || !c || !c->read || !c->norm || !out)
        return IFN_INVALID_ARGUMENT;
    float factors[3];
    for (size_t s = 0; s < 3; s++) {
        float r;
        if (ifn_cpu_decode_bf16(c->read + 2 * s, &r))
            return IFN_FORMAT;
        factors[s] = ifn_nano_round(ifn_cpu_sigmoid(r));
    }
    for (size_t d = 0; d < 3072; d++) {
        float mix = 0;
        for (size_t s = 0; s < 3; s++)
            mix = fmaf(factors[s], src->x[s][d], mix);
        if (!isfinite(mix))
            return IFN_FORMAT;
        out[d] = ifn_nano_round(mix);
    }
    return ifn_nano_norm(out, c->norm, 3072, out);
}

ifn_status ifn_nano_write(const ifn_nano_connection *c, const ifn_nano_streams *src,
                          const float update[3072], const float *extra, ifn_nano_streams *dst) {
    if (!src || !c || !c->write || !c->retention || !update || !dst)
        return IFN_INVALID_ARGUMENT;
    for (size_t s = 0; s < 3; s++) {
        float w, r;
        if (ifn_cpu_decode_bf16(c->write + 2 * s, &w) ||
            ifn_cpu_decode_bf16(c->retention + 2 * s, &r))
            return IFN_FORMAT;
        float keep = fmaf(-0.1f, ifn_cpu_sigmoid(-r), 1);
        float gain = 2 * ifn_cpu_sigmoid(w);
        for (size_t d = 0; d < 3072; d++) {
            float y = update[d] + (extra ? extra[d] : 0);
            float value = fmaf(gain, y, src->x[s][d] * keep);
            if (!isfinite(value))
                return IFN_FORMAT;
            dst->x[s][d] = ifn_nano_round(value);
            if (!isfinite(dst->x[s][d]))
                return IFN_FORMAT;
        }
    }
    return IFN_OK;
}
