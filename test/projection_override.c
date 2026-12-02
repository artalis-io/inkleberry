/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * CPU stubs establish intervention boundaries, never numerical correctness. */
#include "projection_override.h"
#include <assert.h>
#include <stdlib.h>
static ifn_session *ifn_projection_test_session;
static unsigned ifn_projection_test_prefill, ifn_projection_test_forward;
static int ifn_projection_test_failure;

int ifn_prefill_gemm_h(void *handle, const ifn_cuda_c_linear_weight *w, const void *input,
                       float *output, void *scratch, int32_t batch, void *stream) {
    ifn_session *s = ifn_projection_test_session;
    assert(handle == s->blas &&
           w == (ifn_projection_enabled == 1 ? &s->model.layers[0].w_qrgs : &ifn_projection_bf16));
    assert(input == (batch > 8 ? s->p_attn_in_h[0] : s->attn_in_h[0]));
    assert(output == (batch > 8 ? s->p_qrgs : s->qrgs));
    assert(scratch == s->p_w_f16 && (batch == 2048 || batch == 1 || batch == 5) &&
           stream == s->stream);
    if (batch > 8)
        ifn_projection_test_prefill++;
    else
        ifn_projection_test_forward++;
    return ifn_projection_test_failure;
}

int main(void) {
    ifn_session *s = calloc(1, sizeof *s);
    assert(s);
    ifn_projection_test_session = s;
    float markers[8] = {0};
    s->p_qrgs = &markers[0];
    s->qrgs = &markers[1];
    s->p_attn_in_h[0] = &markers[2];
    s->attn_in_h[0] = &markers[3];
    s->p_w_f16 = &markers[4];
    s->blas = &markers[5];
    s->stream = &markers[6];
    s->model.layers[0].w_qrgs.kind = 2;
    ifn_ar_model before = s->model;
    ifn_projection_bf16 = s->model.layers[0].w_qrgs;
    ifn_projection_bf16.kind = 0;
    ifn_projection_bf16.rows = 6552;
    ifn_projection_bf16.cols = 2304;
    ifn_projection_bf16.data = &markers[7];
    ifn_test_numeric_trace(s, 2048, 0, "qrgs", s->p_qrgs, 6552);
    assert(!ifn_projection_test_prefill); /* no-op control */
    ifn_projection_enabled = 2;
    ifn_test_numeric_trace(s, 2048, 1, "qrgs", s->p_qrgs, 6552);
    ifn_test_numeric_trace(s, 2048, 0, "key_projection", s->p_qrgs, 6552);
    assert(!ifn_projection_test_prefill && !ifn_projection_test_forward);
    ifn_test_numeric_trace(s, 2048, 0, "qrgs", s->p_qrgs, 6552);
    ifn_test_numeric_trace(s, 5, 0, "qrgs", s->qrgs, 6552);
    ifn_test_numeric_trace(s, 1, 0, "qrgs", s->qrgs, 6552);
    assert(s->status == IFN_OK && ifn_projection_test_prefill == 1 &&
           ifn_projection_test_forward == 2);
    ifn_projection_enabled = 1;
    ifn_test_numeric_trace(s, 1, 0, "qrgs", s->qrgs, 6552);
    assert(ifn_projection_test_forward == 3 && s->status == IFN_OK);
    ifn_projection_enabled = 2;
    assert(!memcmp(&before, &s->model, sizeof before));
    assert(!memcmp(markers, (float[8]){0}, sizeof markers));
    ifn_test_numeric_trace(s, 16, 0, "qrgs", s->p_qrgs, 6552);
    assert(s->status == IFN_INVALID_ARGUMENT && ifn_projection_test_prefill == 1);
    s->status = IFN_OK;
    ifn_test_numeric_trace(s, 2048, 0, "qrgs", s->qrgs, 6552);
    assert(s->status == IFN_INVALID_ARGUMENT);
    s->status = IFN_OK;
    ifn_projection_test_failure = 1;
    ifn_test_numeric_trace(s, 2048, 0, "qrgs", s->p_qrgs, 6552);
    assert(s->status == IFN_GPU_ERROR);
    s->status = IFN_OK;
    ifn_test_numeric_trace(s, 1, 0, "qrgs", s->qrgs, 6552);
    assert(s->status == IFN_GPU_ERROR);
    free(s);
    return 0;
}
