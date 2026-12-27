/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "gdp_step.h"
#include "engine/ordered/checked.h"

ifn_status ifn_nano_gdp_step(ifn_nano_device_history *h, size_t mixer,
                             const ifn_nano_gdp_matrices *m, const ifn_gdp_coefficients *w,
                             const float *input, ifn_gdp_input *x, ifn_gdp_result *y,
                             float *output) {
    if (!m || !w || !input || !x || !y || !output)
        return IFN_INVALID_ARGUMENT;
    const void *current;
    void *next;
    ifn_status status = ifn_nano_history_gdp(h, mixer, sizeof(ifn_gdp_state), &current, &next);
    if (status)
        return status;
    void *s = h->stream;
    if (ifn_checked_bf16_project(m->q, sizeof m->q, input, 3072, x->projected, 3072, s) ||
        ifn_checked_bf16_project(m->k, sizeof m->k, input, 3072, x->projected + 3072, 9216, s) ||
        ifn_checked_bf16_project(m->v, sizeof m->v, input, 3072, x->projected + 12288, 4608, s) ||
        ifn_checked_bf16_project(m->gate, sizeof m->gate, input, 3072, x->gate, 1536, s) ||
        ifn_checked_bf16_project(m->decay, sizeof m->decay, input, 3072, x->decay, 24, s) ||
        ifn_checked_bf16_project(m->beta, sizeof m->beta, input, 3072, x->beta, 72, s) ||
        ifn_checked_gdp(w, x, current, next, y, s) ||
        ifn_checked_bf16_project(m->out, sizeof m->out, y->output, 1536, output, 3072, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
