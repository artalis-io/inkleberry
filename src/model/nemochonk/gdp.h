/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_GDP_H
#define IFN_NANO_GDP_H
#include "checkpoint.h"

/* Borrowed BF16 operands. A mixer index refers to a checkpoint sublayer. */
typedef struct {
    const uint8_t *q, *k, *v, *gate, *decay, *beta, *out;
    const uint8_t *q_taps, *k_taps, *v_taps, *a_log, *dt, *gain;
} ifn_nano_gdp;

ifn_status ifn_nano_bind_gdp(ifn_safetensors *const *shards, size_t count, size_t layer,
                             ifn_nano_gdp *out);
#endif
