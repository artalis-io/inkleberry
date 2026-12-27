/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_SPARSE_TYPES_H
#define IFN_ORDERED_SPARSE_TYPES_H
#include <stdint.h>

typedef struct {
    float scores[8192], prob[16][2048], mass[16];
    uint32_t ids[2048];
    unsigned invalid;
} ifn_sparse_work;
#endif
