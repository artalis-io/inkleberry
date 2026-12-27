/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_RESIDUAL_H
#define IFN_NANO_RESIDUAL_H
#include "model/nemochonk/text.h"

typedef struct {
    float x[3][3072];
} ifn_nano_streams;

/* BF16 boundaries represented in FP32 storage. All buffers are caller-owned.
 * Discard partial destinations after failure. The row norm permits in-place use.
 * Write combines both updates before retention and permits src == dst. */
ifn_status ifn_nano_embed(const ifn_nano_text *, uint32_t token, ifn_nano_streams *);
ifn_status ifn_nano_norm(const float *, const uint8_t *gain, size_t width, float *);
ifn_status ifn_nano_read(const ifn_nano_connection *, const ifn_nano_streams *, float out[3072]);
ifn_status ifn_nano_write(const ifn_nano_connection *, const ifn_nano_streams *,
                          const float update[3072], const float *extra, ifn_nano_streams *);
#endif
