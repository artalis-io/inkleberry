/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ATTENTION_H
#define IFN_NANO_ATTENTION_H
#include "model/nemochonk/text.h"

typedef struct {
    size_t capacity;
    float *index, *keys, *values;
} ifn_nano_cache;

typedef struct {
    float q[4096], iq[512], coeff[4], normalized[3072], attended[4096], scratch[4096], scores[8192],
        output[3072];
    uint32_t ids[2048];
} ifn_nano_query;

/* Prefix rows [0,position) remain immutable. The new row is unpublished
 * storage until the caller advances position after the whole token succeeds. */
ifn_status ifn_nano_attend(const ifn_nano_attention *, const float input[3072], size_t position,
                           const ifn_nano_cache *, ifn_nano_query *);
#endif
