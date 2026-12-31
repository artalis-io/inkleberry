/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_MXFP4_H
#define IFN_CPU_MXFP4_H
#include "ifn_core.h"

enum { IFN_MXFP4_BLOCK_VALUES = 32, IFN_MXFP4_BLOCK_BYTES = 16 };

/* One complete OCP E2M1 block with E8M0 scale. Low nibble first.
 * The caller validates extents. Failure leaves out unchanged. */
ifn_status ifn_cpu_decode_mxfp4(const uint8_t input[IFN_MXFP4_BLOCK_BYTES], uint8_t scale,
                                float out[IFN_MXFP4_BLOCK_VALUES]);
/* Contiguous row-major storage, complete groups, disjoint caller buffers.
 * Discard partial output on failure. */
ifn_status ifn_cpu_mxfp4_linear(const uint8_t *weights, size_t bytes, const uint8_t *scales,
                                size_t scale_bytes, const float *input, size_t cols, float *out,
                                size_t rows);
#endif
