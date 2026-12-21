/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_FORWARD_H
#define IFN_CPU_FORWARD_H
#include "operators.h"

typedef struct {
    const uint8_t *embed, *embed_norm, *final_norm, *unembed;
} ifn_cpu_text_weights;

/* Borrowed views into a validated checkpoint. */
ifn_status ifn_cpu_text_bind(const ifn_inkling_checkpoint *, ifn_cpu_text_weights *);
/* Hidden and logits contain the logical hidden and vocabulary widths. Scratch
 * for readout holds one hidden vector and is disjoint from hidden and logits.
 * On numerical failure, discard the output, which may be partially written. */
ifn_status ifn_cpu_text_embed(const ifn_cpu_text_weights *, uint32_t token, float *hidden);
ifn_status ifn_cpu_text_readout(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_text_weights *,
                                const float *hidden, float *scratch, float *logits);

#endif
