/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_PROJECTION_H
#define IFN_NANO_PROJECTION_H
#include "model/nemochonk/text.h"
/* Validated checkpoint view. Disjoint output and scratch (cols floats).
 * Discard both on error. */
ifn_status ifn_nano_scaled_linear(const ifn_nano_scaled *, const float *, size_t cols, float *,
                                  size_t rows, float *scratch);
#endif
