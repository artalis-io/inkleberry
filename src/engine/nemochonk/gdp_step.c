/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "gdp_step.h"
#include "engine/ordered/checked.h"

#ifdef IFN_BAND_GDP_CONTROL
#include "engine/ordered/bf16_band.h"
#elif defined(IFN_MX8_GDP_CONTROL)
#include "engine/ordered/scaled.h"
#endif

static int ifn_nano_gdp_inputs(const ifn_nano_gdp_matrices *m, const float *input, ifn_gdp_input *x,
                               void *s) {
#ifdef IFN_GDP_JOIN_CONTROL
    /* Both device allocations already use the same row order. Bind their
     * complete spans without extending pointers to individual members. */
    enum { IFN_GDP_STRIDE = 3072 * sizeof(uint16_t) };

    _Static_assert(offsetof(ifn_gdp_input, projected) == 0 &&
                       offsetof(ifn_gdp_input, gate) == 16896 * sizeof(float) &&
                       offsetof(ifn_gdp_input, decay) == 18432 * sizeof(float) &&
                       offsetof(ifn_gdp_input, beta) == 18456 * sizeof(float) &&
                       sizeof(ifn_gdp_input) == 18528 * sizeof(float),
                   "GDP input vector order must match matrix rows");
#ifdef IFN_BAND_GDP_CONTROL
    return ifn_checked_band_project(m->index, IFN_NANO_GDP_GROUPS, m->words, input,
                                    (float *)(void *)x, 18528, s);
#elif defined(IFN_MX8_GDP_CONTROL)
    _Static_assert(offsetof(ifn_nano_gdp_matrices, beta) ==
                       offsetof(ifn_nano_gdp_matrices, decay) + 24 * IFN_GDP_STRIDE,
                   "decay and beta must be contiguous");
    float *rows = (float *)(void *)x;
    const uint8_t *tail = (const uint8_t *)(const void *)m + offsetof(ifn_nano_gdp_matrices, decay);
    return ifn_checked_mxfp8_linear(m->packed, sizeof m->packed, m->scales, sizeof m->scales, input,
                                    3072, rows, 18432, s) ||
           ifn_checked_round_row(rows, 18432, s) ||
           ifn_checked_bf16_project(tail, 96 * IFN_GDP_STRIDE, input, 3072, rows + 18432, 96, s);
#else
    _Static_assert(offsetof(ifn_nano_gdp_matrices, q) == 0 &&
                       offsetof(ifn_nano_gdp_matrices, k) == 3072 * IFN_GDP_STRIDE &&
                       offsetof(ifn_nano_gdp_matrices, v) == 12288 * IFN_GDP_STRIDE &&
                       offsetof(ifn_nano_gdp_matrices, gate) == 16896 * IFN_GDP_STRIDE &&
                       offsetof(ifn_nano_gdp_matrices, decay) == 18432 * IFN_GDP_STRIDE &&
                       offsetof(ifn_nano_gdp_matrices, beta) == 18456 * IFN_GDP_STRIDE &&
                       offsetof(ifn_nano_gdp_matrices, out) == 18528 * IFN_GDP_STRIDE,
                   "GDP input matrix rows must be contiguous");
    return ifn_checked_bf16_project(m, offsetof(ifn_nano_gdp_matrices, out), input, 3072,
                                    (float *)(void *)x, 18528, s);
#endif
#else
    return ifn_checked_bf16_project(m->q, sizeof m->q, input, 3072, x->projected, 3072, s) ||
           ifn_checked_bf16_project(m->k, sizeof m->k, input, 3072, x->projected + 3072, 9216, s) ||
           ifn_checked_bf16_project(m->v, sizeof m->v, input, 3072, x->projected + 12288, 4608,
                                    s) ||
           ifn_checked_bf16_project(m->gate, sizeof m->gate, input, 3072, x->gate, 1536, s) ||
           ifn_checked_bf16_project(m->decay, sizeof m->decay, input, 3072, x->decay, 24, s) ||
           ifn_checked_bf16_project(m->beta, sizeof m->beta, input, 3072, x->beta, 72, s);
#endif
}

static int ifn_nano_gdp_output(const ifn_nano_gdp_matrices *m, const float *input,
                               ifn_nano_gdp_target output, void *s) {
#ifdef IFN_BAND_WRITE_CONTROL
    return ifn_checked_band_write(m->out_index, IFN_NANO_OUT_GROUPS, m->out_words, input,
                                  output.update, output.rows, output.factors, output.dest,
#ifdef IFN_FINITE_WRITE_CONTROL
                                  output.dest == output.rows ? output.invalid : NULL,
#endif
                                  s);
#elif defined(IFN_BAND_1536_CONTROL)
    return ifn_checked_band_project_1536(m->out_index, IFN_NANO_OUT_GROUPS, m->out_words, input,
                                         output, 3072, s);
#else
    return ifn_checked_bf16_project(m->out, sizeof m->out, input, 1536, output, 3072, s);
#endif
}

ifn_status ifn_nano_gdp_step(ifn_nano_device_history *h, size_t mixer,
                             const ifn_nano_gdp_matrices *m, const ifn_gdp_coefficients *w,
                             const float *input, ifn_gdp_input *x, ifn_gdp_result *y,
                             ifn_nano_gdp_target output) {
#ifdef IFN_BAND_WRITE_CONTROL
    if (!output.update || !output.rows || !output.factors || !output.dest)
        return IFN_INVALID_ARGUMENT;
#else
    if (!output)
        return IFN_INVALID_ARGUMENT;
#endif
    if (!m || !w || !input || !x || !y)
        return IFN_INVALID_ARGUMENT;
    const void *current;
    void *next;
    ifn_status status = ifn_nano_history_gdp(h, mixer, sizeof(ifn_gdp_state), &current, &next);
    if (status)
        return status;
    void *s = h->stream;
    if (ifn_nano_gdp_inputs(m, input, x, s) ||
        ifn_checked_gdp(w, x, current, next, y,
#ifdef IFN_FINITE_WRITE_CONTROL
                        output.invalid,
#endif
#ifdef IFN_GDP_FUSE_CONTROL
                        h->capture_conv ? y->conv : NULL,
#endif
                        s) ||
        ifn_nano_gdp_output(m, y->output, output, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
