/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 tensorfish; Copyright (c) 2026 Artalis
 * Target-forward translation; the shared phases retain the original launch order. */
#include "engine_forward_phases.h"

void ifn_ar_forward(ifn_session *s, int32_t batch, bool lm) {
    ifn_forward_state state;
    ifn_forward_begin(s, batch, &state);
    for (unsigned vi = 0; vi < IFN_INKLING_VISITS; vi++) {
        ifn_forward_input(s, batch, vi, &state);
        ifn_forward_qkv(s, batch, vi, &state);
        ifn_forward_attention(s, batch, vi, &state);
        ifn_forward_output(s, batch, vi, &state);
        ifn_forward_mlp_input(s, batch, vi, &state);
        ifn_forward_experts(s, batch, vi, &state);
        ifn_forward_post(s, batch, vi, &state);
        if (s->status != IFN_OK)
            return;
    }
    ifn_forward_finish(s, batch, lm, &state);
}
