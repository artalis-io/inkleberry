/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_TEXT_H
#define IFN_NANO_TEXT_H
#include "gdp.h"
#include "experts.h"

/* Borrowed views, valid while the admitted checkpoint remains open. */
typedef struct {
    const uint8_t *read, *norm, *write, *retention;
} ifn_nano_connection;

typedef struct {
    const uint8_t *weight, *scale;
    size_t rows, cols;
} ifn_nano_scaled;

typedef struct {
    ifn_nano_scaled q, k, v, o, iq;
    const uint8_t *ik, *coeff, *q_gain, *q_bias, *k_gain, *k_bias;
} ifn_nano_attention;

typedef struct {
    ifn_nano_connection shortcut;
    const uint8_t *gate, *bias, *down, *norm, *up;
} ifn_nano_router;

typedef struct {
    size_t layer;
    char mixer, ffn;
    ifn_nano_connection attention, feed;
    ifn_nano_gdp gdp;
    ifn_nano_attention sparse;
    ifn_nano_router router;
    ifn_nano_scaled w1, w2;
} ifn_nano_block;

typedef struct {
    const ifn_nano_checkpoint *owner;
    const uint8_t *embedding, *output;
    ifn_nano_connection readout;
    ifn_nano_block blocks[40];
} ifn_nano_text;

/* Bind once, before allocating session state. Expert views are resolved by
 * ID on demand against the prevalidated immutable directory. */
ifn_status ifn_nano_bind_text(const ifn_nano_checkpoint *, ifn_nano_text *);
#endif
