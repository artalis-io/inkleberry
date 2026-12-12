/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_FORWARD_H
#define IFN_CPU_FORWARD_H
#include "simd.h"

typedef struct {
    const uint8_t *embed, *embed_norm, *final_norm, *unembed;
} ifn_cpu_text_weights;

/* Borrowed views into a validated checkpoint. */
ifn_status ifn_cpu_text_bind(const ifn_inkling_checkpoint *, ifn_cpu_text_weights *);
ifn_status ifn_cpu_rmsnorm(const float *input, const uint8_t *gain, size_t count, float *out);
/* Hidden and logits contain the logical hidden and vocabulary widths. Scratch
 * for readout holds one hidden vector and is disjoint from hidden and logits.
 * On numerical failure, discard the output, which may be partially written. */
ifn_status ifn_cpu_text_embed(const ifn_cpu_text_weights *, uint32_t token, float *hidden);
ifn_status ifn_cpu_text_readout(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_text_weights *,
                                const float *hidden, float *scratch, float *logits);

/* Four channel-major BF16 taps, oldest first. History holds three width-sized
 * slots, private to one lane and visit. Call at consecutive positions,
 * starting at zero. History, input and output are disjoint. On failure only
 * output may be partially written. */
ifn_status ifn_cpu_static_conv(const uint8_t *taps, size_t tap_bytes, float *history,
                               size_t history_count, const float *input, size_t width,
                               size_t position, float *out);
#endif
