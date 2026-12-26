/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_MXFP4_H
#define IFN_CPU_MXFP4_H
#include "ifn_core.h"

enum { IFN_MXFP4_BLOCK_VALUES = 32, IFN_MXFP4_BLOCK_BYTES = 16 };

/* One complete OCP E2M1 block with E8M0 scale. Low nibble first.
 * The caller validates extents. Failure leaves out unchanged. */
ifn_status ifn_cpu_decode_mxfp4(const uint8_t input[IFN_MXFP4_BLOCK_BYTES], uint8_t scale,
                                float out[IFN_MXFP4_BLOCK_VALUES]);
#endif
