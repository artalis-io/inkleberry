/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mixer.h"
#include <math.h>
#include <string.h>

/* BF16 round-to-nearest-even boundaries of the scalar reference profile. */
static float ifn_nano_round(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    bits = (bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, sizeof bits);
    return x;
}

static ifn_status ifn_nano_project(ifn_cpu_bf16_dot_fn dot, const uint8_t *matrix, size_t rows,
                                   const float *x, size_t cols, float *y) {
    if (!matrix)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_cpu_linear(dot, matrix, rows, x, cols, y);
    if (status)
        return status;
    for (size_t i = 0; i < rows; i++) {
        y[i] = ifn_nano_round(y[i]);
        if (!isfinite(y[i]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

static ifn_status ifn_nano_conv(const uint8_t *taps, size_t base, size_t width,
                                const ifn_nano_history *s, ifn_nano_workspace *w) {
    for (size_t c = 0; c < width; c++) {
        float x = 0;
        for (size_t j = 0; j < 4; j++) {
            float a;
            if (ifn_cpu_decode_bf16(taps + 8 * c + 2 * j, &a))
                return IFN_FORMAT;
            x +=
                a * (j == 3 ? w->projected[base + c] : s->history[(s->position + j) % 3][base + c]);
        }
        if (!isfinite(x))
            return IFN_FORMAT;
        w->conv[base + c] = ifn_nano_round(x * ifn_cpu_sigmoid(x));
        if (!isfinite(w->conv[base + c]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

static ifn_status ifn_nano_unit(const float *x, float *y) {
    float square = ifn_cpu_dot(x, x, 128);
    if (!isfinite(square))
        return IFN_FORMAT;
    float scale = 1 / sqrtf(square + 1e-6f);
    for (size_t i = 0; i < 128; i++)
        y[i] = x[i] * scale;
    return IFN_OK;
}

static ifn_status ifn_nano_head(const ifn_nano_gdp *g, size_t h, ifn_nano_history *next,
                                ifn_nano_workspace *w) {
    float a, b, q[128], k[128];
    if (ifn_cpu_decode_bf16(g->a_log + 2 * h, &a) || ifn_cpu_decode_bf16(g->dt + 2 * h, &b) ||
        ifn_nano_unit(w->conv + h * 128, q))
        return IFN_FORMAT;
    float x = w->decay[h] + b;
    float rate = expf(a) * (fmaxf(x, 0) + log1pf(expf(-fabsf(x))));
    if (!isfinite(rate))
        return IFN_FORMAT;
    float decay = expf(-rate);
    for (size_t r = 0; r < 64; r++)
        for (size_t i = 0; i < 128; i++)
            next->state[h][r][i] *= decay;
    for (size_t j = 3 * h; j < 3 * h + 3; j++) {
        if (ifn_nano_unit(w->conv + 3072 + 128 * j, k))
            return IFN_FORMAT;
        float beta = ifn_cpu_sigmoid(w->beta[j]);
        for (size_t r = 0; r < 64; r++) {
            float *row = next->state[h][r];
            float diff = beta * (w->conv[12288 + 64 * j + r] - ifn_cpu_dot(row, k, 128));
            for (size_t i = 0; i < 128; i++) {
                row[i] += k[i] * diff;
                if (!isfinite(row[i]))
                    return IFN_FORMAT;
            }
        }
    }
    float *u = w->gated + 64 * h;
    for (size_t r = 0; r < 64; r++) {
        float z = w->gate[64 * h + r];
        u[r] = ifn_nano_round(ifn_cpu_dot(next->state[h][r], q, 128) / sqrtf(128)) *
               (z * ifn_cpu_sigmoid(z));
    }
    float square = ifn_cpu_dot(u, u, 64);
    if (!isfinite(square))
        return IFN_FORMAT;
    float inv = 1 / sqrtf(square / 64 + 1e-5f);
    for (size_t r = 0; r < 64; r++) {
        float gain;
        if (ifn_cpu_decode_bf16(g->gain + 2 * (64 * h + r), &gain))
            return IFN_FORMAT;
        u[r] = ifn_nano_round(u[r] * inv * gain);
        if (!isfinite(u[r]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

ifn_status ifn_nano_mixer(const ifn_nano_gdp *g, ifn_cpu_bf16_dot_fn dot, const float input[3072],
                          const ifn_nano_history *current, ifn_nano_history *next,
                          ifn_nano_workspace *w, bool cancelled) {
    if (!g || !dot || !input || !current || !next || next == current || !w || !g->q_taps ||
        !g->k_taps || !g->v_taps || !g->a_log || !g->dt || !g->gain)
        return IFN_INVALID_ARGUMENT;
    if (cancelled)
        return IFN_CANCELLED;
    if (current->position >= 8192)
        return IFN_LIMIT;

    const struct {
        const uint8_t *weight;
        size_t rows;
        float *dest;
    } ops[] = {{g->q, 3072, w->projected},         {g->k, 9216, w->projected + 3072},
               {g->v, 4608, w->projected + 12288}, {g->gate, 1536, w->gate},
               {g->decay, 24, w->decay},           {g->beta, 72, w->beta}};

    for (size_t i = 0; i < sizeof ops / sizeof *ops; i++) {
        ifn_status status =
            ifn_nano_project(dot, ops[i].weight, ops[i].rows, input, 3072, ops[i].dest);
        if (status)
            return status;
    }
    if (ifn_nano_conv(g->q_taps, 0, 3072, current, w) ||
        ifn_nano_conv(g->k_taps, 3072, 9216, current, w) ||
        ifn_nano_conv(g->v_taps, 12288, 4608, current, w))
        return IFN_FORMAT;
    *next = *current;
    memcpy(next->history[next->position % 3], w->projected, sizeof w->projected);
    next->position++;
    for (size_t h = 0; h < 24; h++)
        if (ifn_nano_head(g, h, next, w))
            return IFN_FORMAT;
    return ifn_nano_project(dot, g->out, 3072, w->gated, 1536, w->output);
}
