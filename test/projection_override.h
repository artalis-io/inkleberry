/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Test-only output intervention. Never change live model descriptors: doing so
 * would also select another Q/K/V fusion/input path. */
#ifndef IFN_TEST_PROJECTION_OVERRIDE_H
#define IFN_TEST_PROJECTION_OVERRIDE_H
#include "engine_internal.h"
#include "checked_prefill.h"
#include <string.h>
static ifn_cuda_c_linear_weight ifn_projection_bf16;
static unsigned ifn_projection_enabled, ifn_projection_prefill_calls, ifn_projection_forward_calls;

void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    if (!ifn_projection_enabled || s->status != IFN_OK || visit != 0 || strcmp(stage, "qrgs"))
        return;
    if (batch < 1 || batch > 2048 || width != 6552 || s->schedule[0].layer != 0 ||
        s->model.layers[0].w_qrgs.kind != 2 ||
        (ifn_projection_enabled != 1 && ifn_projection_enabled != 2) ||
        ifn_projection_bf16.kind != 0 || ifn_projection_bf16.rows != 6552 ||
        ifn_projection_bf16.cols != 2304 || !ifn_projection_bf16.data) {
        s->status = IFN_INVALID_ARGUMENT;
        return;
    }
    /* Existing prefill uses batches >=32, forward uses 1..8. Reject the gap
     * instead of silently interpreting a prefill buffer as a forward buffer. */
    const void *input = batch > 8 ? s->p_attn_in_h[0] : s->attn_in_h[0];
    float *output = batch > 8 ? s->p_qrgs : s->qrgs;
    if (!s->blas || data != output || (batch > 8 && (batch < 32 || batch % 8))) {
        s->status = IFN_INVALID_ARGUMENT;
        return;
    }
    const ifn_cuda_c_linear_weight *weight =
        ifn_projection_enabled == 1 ? &s->model.layers[0].w_qrgs : &ifn_projection_bf16;
    /* The FP16-input linear bridge has no BF16 implementation. Reuse the
     * checked cuBLAS path for both weights instead; NVFP4 replay controls its
     * different decode reduction path. No custom arithmetic is introduced. */
    ifn_ar_model before = s->model;
    if (ifn_prefill_gemm_h(s->blas, weight, input, output, s->p_w_f16, batch, s->stream))
        s->status = IFN_GPU_ERROR;
    if (memcmp(&before, &s->model, sizeof before))
        s->status = IFN_INVALID_ARGUMENT;
    if (batch > 8)
        ifn_projection_prefill_calls++;
    else
        ifn_projection_forward_calls++;
}
#endif
