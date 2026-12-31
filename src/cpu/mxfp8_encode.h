/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_MXFP8_ENCODE_H
#define IFN_CPU_MXFP8_ENCODE_H
#include "weight_decode.h"

/* Convert one BF16 block with a positive normal power-of-two F32 divisor.
 * Inputs are little endian. E4M3FN rounds to nearest even and saturates.
 * Output spans must be disjoint and are unchanged on failure. */
ifn_status ifn_cpu_pack_mxfp8(const uint8_t input[2 * IFN_CPU_MXFP8_BLOCK],
                              const uint8_t divisor[4], uint8_t values[IFN_CPU_MXFP8_BLOCK],
                              uint8_t *scale);
/* Round-trip one activation or cache group through E4M3FN with the
 * smallest enclosing power-of-two scale. Count is 32 or 128. Allows
 * in-place conversion. Failure leaves output and scale unchanged. */
ifn_status ifn_cpu_dynamic_fp8(const float *input, size_t count, float floor_amax, float *out,
                               uint8_t *scale);
#endif
