/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "weights_internal.h"
#include "mini_geometry.h"
#include "checked_cuda.h"

static int ifn_gpu_cuda_local_pack(void *c, const void *a, void *b, void *d, void *e, int r, int k,
                                   int kind, float *scale, void *s) {
    (void)c;
    return ifn_cuda_pack(a, b, d, e, r, k, kind, scale, s);
}

static int ifn_gpu_cuda_local_expert(void *c, const void *a, const void *b, void *d, void *e,
                                     void *f, int n, int r, int k, void *s) {
    (void)c;
    return ifn_cuda_expert(a, b, d, e, f, n, r, k, s);
}

static int ifn_gpu_cuda_local_rnn(void *c, const void *a, void *b, void *d, void *e, void *s) {
    (void)c;
    return ifn_cuda_rnn(a, b, d, e, s);
}

static int ifn_gpu_cuda_local_fold(void *c, const void *a, const void *b, const void *d, void *e,
                                   void *f, void *s) {
    (void)c;
    return ifn_cuda_fold(a, b, d, e, f, IFN_INKLING_VOCAB, s);
}

ifn_status ifn_gpu_weights_create(const ifn_weight_config *c, const ifn_options *a,
                                  ifn_gpu_weights **out) {
    const ifn_weight_backend backend = {.device = ifn_cuda_device_backend(),
                                        .transforms = {.pack = ifn_gpu_cuda_local_pack,
                                                       .expert = ifn_gpu_cuda_local_expert,
                                                       .rnn = ifn_gpu_cuda_local_rnn,
                                                       .fold = ifn_gpu_cuda_local_fold}};
    return ifn_weights_create(c, a, &backend, out);
}

ifn_status ifn_gpu_weights_load(ifn_gpu_weights *w, const ifn_inkling_checkpoint *c) {
    return ifn_weights_load(w, c);
}

ifn_status ifn_gpu_weights_destroy(ifn_gpu_weights **w) {
    return ifn_weights_destroy(w);
}

ifn_status ifn_gpu_weights_get_plan(ifn_gpu_weights *w, ifn_weight_plan *p) {
    return ifn_weights_get_plan(w, p);
}

ifn_status ifn_gpu_weights_get_span(ifn_gpu_weights *w, size_t i, ifn_weight_span *p) {
    return ifn_weights_get_span(w, i, p);
}

ifn_status ifn_gpu_weights_get_view(ifn_gpu_weights *w, size_t i, ifn_weight_view *p) {
    return ifn_weights_get_view(w, i, p);
}

ifn_status ifn_gpu_weights_read(ifn_gpu_weights *w, size_t i, uint64_t o, void *p, size_t n) {
    return ifn_weights_read(w, i, o, p, n);
}
