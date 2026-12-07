/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private launch-policy experiment: shared projections, existing B1 attention.
 * Borrowed row positions are prepared once per forward; no per-visit host copy. */
#ifndef IFN_TEST_BATCH_SPEC_ATTENTION_H
#define IFN_TEST_BATCH_SPEC_ATTENTION_H

static int ifn_batch2_attention_inputs(ifn_session *s, ifn_batch2_trial *t) {
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        for (unsigned row = 0; row < 2; row++)
            t->host_attention_positions[i][row] = t->lane[i].position + (int32_t)row;
    return ifn_cuda_memcpy_h2d_async(t->attention_positions, t->host_attention_positions,
                                     sizeof t->host_attention_positions, s->stream);
}

#include "../src/engine/batch_row_attention.h"
#endif
