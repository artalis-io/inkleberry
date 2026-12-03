/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_internal.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
extern void ifn_test_forward_original(ifn_session *, int32_t, bool);
extern unsigned char ifn_test_forward_bytes[2][1048576];
extern size_t ifn_test_forward_sizes[2];
extern unsigned ifn_test_forward_side;

int main(void) {
    ifn_gpu_weights *w = calloc(1, sizeof *w);
    ifn_session *s = calloc(1, sizeof *s);
    float *queries = calloc(100000, sizeof(float));
    assert(w && s && queries);
    w->config.with_mtp = 1;
    s->weights = w;
    s->config = (ifn_session_config)IFN_SESSION_CONFIG_INIT;
    s->config.context_tokens = 64;
    ifn_ar_layout(s, 1024);
    s->capacity = s->offset;
    s->arena = malloc(s->capacity);
    assert(s->arena);
    ifn_ar_layout(s, 1024);
    s->model.cross_pass_queries = s->model.cross_pass_kv_queries = queries;
    for (unsigned i = 0; i < IFN_INKLING_LAYERS; i++)
        s->model.attn_queries[i < IFN_INKLING_LAYERS - 1 ? i : 0] = queries;
    unsigned cases = 0;
    for (unsigned mode = 0; mode < 2; mode++)
        for (unsigned half = 0; half < 2; half++)
            for (unsigned mtp = 0; mtp < 2; mtp++)
                for (unsigned verify = 0; verify < 2; verify++)
                    for (int32_t batch = 1; batch <= 8; batch *= 2)
                        for (unsigned lm = 0; lm < 2; lm++) {
                            w->config.mode = mode ? 2 : 0;
                            s->use_mtp = mtp;
                            s->verifying = verify;
                            for (unsigned i = 0; i < IFN_INKLING_LAYERS; i++)
                                s->model.layers[i].w_qrgs.kind = half ? 2 : 0;
                            ifn_test_forward_sizes[0] = ifn_test_forward_sizes[1] = 0;
                            ifn_test_forward_side = 0;
                            ifn_test_forward_original(s, batch, lm);
                            ifn_test_forward_side = 1;
                            ifn_ar_forward(s, batch, lm);
                            assert(ifn_test_forward_sizes[0] == ifn_test_forward_sizes[1]);
                            assert(!memcmp(ifn_test_forward_bytes[0], ifn_test_forward_bytes[1],
                                           ifn_test_forward_sizes[0]));
                            cases++;
                        }
    assert(cases == 128);
    free(s->arena);
    free(queries);
    free(s);
    free(w);
    return 0;
}
