/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_MIXER_H
#define IFN_NANO_MIXER_H
#include "model/nemochonk/gdp.h"
#include "cpu/operators.h"

typedef struct {
    size_t position;
    float history[3][16896];
    float state[24][64][128];
} ifn_nano_history;

typedef struct {
    float projected[16896], conv[16896], gate[1536], decay[24], beta[72], gated[1536], output[3072];
} ifn_nano_workspace;

/* Single lane, one normalized row. Caller supplies a validated binding,
 * distinct state buffers and scratch. Zero initialize current at reset.
 * Publish next and workspace output only on success. */
ifn_status ifn_nano_mixer(const ifn_nano_gdp *g, ifn_cpu_bf16_dot_fn dot, const float input[3072],
                          const ifn_nano_history *current, ifn_nano_history *next,
                          ifn_nano_workspace *work, bool cancelled);
#endif
