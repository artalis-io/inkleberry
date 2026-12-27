/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ATTENTION_STEP_H
#define IFN_NANO_ATTENTION_STEP_H
#include "scaled_step.h"
#include "sparse_step.h"

typedef struct {
    uint16_t gain[3072], bias[3072], ik[128][3072], weights[4][3072];
    float q[4096], iq[512], coeff[4], normalized[3072], index[128], key[256], value[256];
    float attended[4096], output[3072];
    uint8_t scales[9];
    ifn_sparse_work work;
} ifn_nano_attention_scratch;

typedef struct {
    unsigned invalid;
    uint8_t scales[9];
} ifn_nano_attention_status;

/* Borrow the normalized input, session-owned device scratch and
 * host status through synchronization. Stages only the current row.
 * The caller commits history once all blocks succeed. */
ifn_status ifn_nano_device_attention(ifn_nano_device_history *, size_t mixer,
                                     const ifn_nano_attention *, const float *input,
                                     ifn_nano_attention_scratch *, ifn_nano_scaled_scratch *,
                                     ifn_nano_attention_status *host);
#endif
