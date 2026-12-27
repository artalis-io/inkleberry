/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_SCALED_STEP_H
#define IFN_NANO_SCALED_STEP_H
#include "history.h"
#include "model/nemochonk/text.h"

/* Reusable single-matrix device staging for the admitted text profile.
 * The largest projection has 12288 x 3072 elements, in either orientation.
 * Allocate once via the session backend. Never instantiate on the stack. */
typedef struct {
    uint16_t source[12288 * 3072];
    float divisors[12288 * 3072 / 32];
    uint8_t packed[12288 * 3072], scales[12288 * 3072 / 32];
    float input[12288];
    uint8_t activation_scales[12288 / 32];
    unsigned invalid;
    float curve[0x7f80];
} ifn_nano_scaled_scratch;

/* Borrow the admitted matrix, disjoint device spans and a host status
 * word until sync. Caller checks numerical results before publication. */
ifn_status ifn_nano_device_scaled(ifn_nano_device_history *, const ifn_nano_scaled *,
                                  const float *x, size_t cols, float *y, size_t rows,
                                  ifn_nano_scaled_scratch *, unsigned *host_invalid);

typedef struct {
    float hidden[12288], shared[3072];
} ifn_nano_dense_scratch;

/* Call once before dense/shared execution. The curve matches the host
 * libm profile at every representable nonnegative BF16 W1 output. */
ifn_status ifn_nano_prepare_curve(const ifn_device_backend *, void *stream,
                                  ifn_nano_scaled_scratch *);

ifn_status ifn_nano_device_dense(ifn_nano_device_history *, const ifn_nano_block *,
                                 const float *input, ifn_nano_dense_scratch *,
                                 ifn_nano_scaled_scratch *, unsigned *host_invalid);
#endif
