/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_WEIGHT_DECODE_H
#define IFN_CPU_WEIGHT_DECODE_H

#include <ifn_core.h>
#include "../core/quant_blocks.h"

enum {
    IFN_CPU_NVFP4_BLOCK = IFN_NVFP4_BLOCK_VALUES,
    IFN_CPU_NVFP4_BYTES = IFN_CPU_NVFP4_BLOCK / IFN_NVFP4_VALUES_PER_BYTE,
    IFN_CPU_MXFP8_BLOCK = IFN_MXFP8_BLOCK_VALUES
};

/* Internal CPU primitives. The weight-view caller validates the byte extents
 * before passing one complete packed block. The destination is unchanged on
 * failure. All conversions use finite FP32 with round-to-nearest. */
ifn_status ifn_cpu_nvfp4_outer_scale(float amax, float denominator, float *out);
typedef ifn_status (*ifn_cpu_nvfp4_fn)(const uint8_t *, uint8_t, float, float *);
ifn_status ifn_cpu_nvfp4_block_scale(uint8_t scale, float outer, float *out);
ifn_status ifn_cpu_decode_nvfp4(const uint8_t input[IFN_CPU_NVFP4_BYTES], uint8_t scale,
                                float outer, float out[IFN_CPU_NVFP4_BLOCK]);
ifn_status ifn_cpu_decode_mxfp8(const uint8_t input[IFN_CPU_MXFP8_BLOCK], uint8_t scale,
                                float out[IFN_CPU_MXFP8_BLOCK]);
ifn_status ifn_cpu_decode_bf16(const uint8_t input[2], float *out);
ifn_status ifn_cpu_decode_f32(const uint8_t input[4], float *out);

#endif
