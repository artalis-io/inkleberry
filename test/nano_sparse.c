/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/sparse.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    float index[2049 * 128], k[2049 * 256], v[2049 * 256], q[4096], out[4096], scores[2049];
    uint32_t ids[2048];
} ifn_fixture;

static int ifn_trial(ifn_fixture *f) {
    float iq[512] = {0}, weights[4] = {1, 1, 1, 1};
    iq[0] = 1;
    iq[128] = -1;
    iq[256] = 2;
    iq[384] = 1;
    for (size_t i = 0; i < 2049; i++) {
        f->index[i * 128] = (float)(i / 2);
        f->k[i * 256] = (float)(i % 2);
        f->v[i * 256] = i == 1 ? 2048.0f : (float)(i % 2);
    }
    for (size_t i = 0; i < 16; i++)
        f->q[i * 256] = (float)i;
    const size_t lengths[] = {1, 2047, 2048, 2049};
    for (size_t j = 0; j < 4; j++) {
        size_t n = lengths[j];
        if (ifn_nano_sparse(n, f->index, iq, weights, f->k, f->v, f->q, f->scores, f->ids, f->out))
            return 1;
        for (size_t i = 0; i < n && i < 2048; i++)
            printf("%u ", (unsigned)f->ids[i]);
        for (size_t h = 0; h < 16; h++)
            printf("%.9g ", f->out[h * 256]);
        puts("");
    }
    f->index[0] = NAN;
    return ifn_nano_sparse(1, f->index, iq, weights, f->k, f->v, f->q, f->scores, f->ids, f->out) !=
           IFN_FORMAT;
}

int main(void) {
    ifn_fixture *f = calloc(1, sizeof *f);
    int failed = !f || ifn_trial(f);
    free(f);
    return failed;
}
