/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "attention_step.h"
#include "engine/ordered/checked.h"
#include "engine/ordered/residual.h"
#include "engine/ordered/scaled.h"
#include "engine/ordered/sparse.h"

#ifndef IFN_NANO_ALL_WEIGHTS
static int ifn_nano_index_norm(ifn_nano_device_history *h, ifn_nano_attention_scratch *w,
                               const uint8_t *gain, const uint8_t *bias, const float *input,
                               unsigned width, float *out) {
    const ifn_device_backend *b = &h->memory;
    size_t bytes = width * sizeof(uint16_t);
    return b->copy(b->context, w->gain, gain, bytes, IFN_COPY_H2D, h->stream) ||
           b->copy(b->context, w->bias, bias, bytes, IFN_COPY_H2D, h->stream) ||
           ifn_checked_layer_norm(input, w->gain, w->bias, width, 1e-6f, out, h->stream);
}

#endif

ifn_status ifn_nano_device_attention(ifn_nano_device_history *h, size_t mixer,
                                     const ifn_nano_attention_source *a, const float *input,
                                     ifn_nano_attention_scratch *w, ifn_nano_scaled_scratch *scaled,
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
                                     const float *rows, const float *factors, float *mixed,
#endif
                                     ifn_nano_attention_status *result) {
    if (!h || !h->ready || !h->memory.copy || !h->memory.sync || mixer >= 8 || !a || !input || !w ||
        !scaled || !result)
        return IFN_INVALID_ARGUMENT;
#ifndef IFN_NANO_ALL_WEIGHTS
    if (!a->ik || !a->coeff || !a->q_gain || !a->q_bias || !a->k_gain || !a->k_bias)
        return IFN_INVALID_ARGUMENT;
#endif
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
#ifndef IFN_SPARSE_STATUS_CONTROL
    unsigned *invalid = &result->invalid;
    const ifn_device_backend *b = &h->memory;
#endif
    void *s = h->stream;
#ifdef IFN_NANO_ALL_WEIGHTS
    if (ifn_checked_layer_norm(input, a->q_gain, a->q_bias, 3072, 1e-6f, w->normalized, s) ||
        ifn_checked_bf16_project(a->ik, sizeof a->ik, input, 3072, w->index, 128, s) ||
        ifn_checked_layer_norm(w->index, a->k_gain, a->k_bias, 128, 1e-6f, w->index, s) ||
        ifn_checked_bf16_project(a->coeff, sizeof a->coeff, input, 3072, w->coeff, 4, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    ifn_status status =
        ifn_nano_apply_scaled(h, a->iq, sizeof a->iq, w->normalized, 3072, w->iq, 512, scaled);
#ifdef IFN_MX8_TRIPLET_CONTROL
    /* Only these three projections consume the same unnormalized activation. */
    const ifn_mxfp8_projection views[3] = {
        {a->q, sizeof a->q, w->q, 4096},
        {a->k, sizeof a->k, w->key, 256},
        {a->v, sizeof a->v, w->value, 256},
    };
    if (!status && (
#ifndef IFN_FP8_SOURCE_CONTROL
                       h->memory.copy(h->memory.context, scaled->input, input, 3072 * sizeof(float),
                                      IFN_COPY_D2D, s) ||
#endif
                       ifn_checked_mxfp8_triplet(views, scaled->input,
#ifdef IFN_FP8_SOURCE_CONTROL
                                                 input,
#endif
                                                 3072, scaled->activation_scales, s))) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#else
    if (!status)
        status = ifn_nano_apply_scaled(h, a->q, sizeof a->q, input, 3072, w->q, 4096, scaled);
    if (!status)
        status = ifn_nano_apply_scaled(h, a->k, sizeof a->k, input, 3072, w->key, 256, scaled);
    if (!status)
        status = ifn_nano_apply_scaled(h, a->v, sizeof a->v, input, 3072, w->value, 256, scaled);
#endif
#else
    if (ifn_nano_index_norm(h, w, a->q_gain, a->q_bias, input, 3072, w->normalized) ||
        b->copy(b->context, w->ik, a->ik, sizeof w->ik, IFN_COPY_H2D, s) ||
        ifn_checked_bf16_project(w->ik, sizeof w->ik, input, 3072, w->index, 128, s) ||
        ifn_nano_index_norm(h, w, a->k_gain, a->k_bias, w->index, 128, w->index) ||
        b->copy(b->context, w->weights, a->coeff, sizeof w->weights, IFN_COPY_H2D, s) ||
        ifn_checked_bf16_project(w->weights, sizeof w->weights, input, 3072, w->coeff, 4, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    ifn_status status =
        ifn_nano_device_scaled(h, &a->iq, w->normalized, 3072, w->iq, 512, scaled, invalid);
    if (!status)
        status = ifn_nano_device_scaled(h, &a->q, input, 3072, w->q, 4096, scaled, invalid);
    if (!status)
        status = ifn_nano_device_scaled(h, &a->k, input, 3072, w->key, 256, scaled, invalid);
    if (!status)
        status = ifn_nano_device_scaled(h, &a->v, input, 3072, w->value, 256, scaled, invalid);
#endif
    if (status)
        return status;
#ifdef IFN_FP8_STAGE_CONTROL
    status = ifn_nano_stage_row(h, mixer, w->index, w->key, w->value, w->iq, w->scales);
#else
    if (ifn_checked_fp8_groups(w->iq, 512, 128, 1e-10f, w->scales, 4, s) ||
        ifn_checked_fp8_groups(w->index, 128, 128, 1e-10f, w->scales + 4, 1, s) ||
        ifn_checked_fp8_groups(w->key, 256, 128, 0, w->scales + 5, 2, s) ||
        ifn_checked_fp8_groups(w->value, 256, 128, 0, w->scales + 7, 2, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#ifndef IFN_SPARSE_STATUS_CONTROL
    if (b->copy(b->context, result->scales, w->scales, sizeof w->scales, IFN_COPY_D2H, s) ||
        b->sync(b->context, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    for (size_t i = 0; i < sizeof result->scales; ++i)
        if (result->scales[i] == 255)
            return IFN_FORMAT;
#endif
    status = ifn_nano_stage_row(h, mixer, w->index, w->key, w->value);
#endif
    if (!status)
        status = ifn_nano_sparse_step(h, mixer, w->iq, w->coeff, w->q, &w->work, w->attended);
    if (status)
        return status;
#ifdef IFN_SPARSE_STATUS_CONTROL
    /* Conversion errors cannot supply addresses. Selection permutes only
     * causal positions, and this staged row is discarded on any error. */
    if (ifn_checked_sparse_status(&w->work, w->scales, sizeof w->scales, result, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#else
    if (b->copy(b->context, invalid, &w->work.invalid, sizeof *invalid, IFN_COPY_D2H, s) ||
        b->sync(b->context, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    if (*invalid)
        return IFN_FORMAT;
#endif
#ifndef IFN_FP8_ROUND_CONTROL
    if (ifn_checked_round_row(w->attended, 4096, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#endif
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
#ifdef IFN_FP8_CURVE_CONTROL
    if (ifn_checked_observed_groups(w->attended, 4096, NULL, 0, scaled->input,
                                    scaled->activation_scales, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
#endif
    const ifn_nano_output_matrix down = {a->o, 4096};
    return ifn_nano_project_write(h, &down, w->attended, w->output, scaled, rows, NULL, factors,

#ifdef IFN_FINITE_WRITE_CONTROL
                                  NULL,
#endif
                                  mixed);
#elif defined(IFN_NANO_ALL_WEIGHTS)
    return ifn_nano_apply_scaled(h, a->o, sizeof a->o, w->attended, 4096, w->output, 3072, scaled);
#else
    return ifn_nano_device_scaled(h, &a->o, w->attended, 4096, w->output, 3072, scaled, invalid);
#endif
}
