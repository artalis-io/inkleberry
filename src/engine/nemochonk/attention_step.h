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

#ifdef IFN_SPARSE_STATUS_CONTROL
#ifndef IFN_NANO_ALL_WEIGHTS
#error "Deferred sparse validation requires resident projections"
#endif
typedef unsigned ifn_nano_attention_status;
#else
typedef struct {
    unsigned invalid;
    uint8_t scales[9];
} ifn_nano_attention_status;
#endif

#ifdef IFN_NANO_ALL_WEIGHTS
typedef struct {
    uint16_t q_gain[3072], q_bias[3072], k_gain[128], k_bias[128];
    uint16_t ik[128][3072], coeff[4][3072];
    uint8_t iq[512 * 3072 / 32 * 33], q[4096 * 3072 / 32 * 33];
    uint8_t k[256 * 3072 / 32 * 33], v[256 * 3072 / 32 * 33], o[3072 * 4096 / 32 * 33];
} ifn_nano_attention_source;
#else
typedef ifn_nano_attention ifn_nano_attention_source;
#endif

/* Borrow the normalized input, session-owned device scratch and
 * status through synchronization. With deferred validation pass the
 * sticky device word and check it before publishing state or logits.
 * Otherwise pass host scratch. Stages only the current row.
 * The caller commits history once all blocks succeed. */
ifn_status ifn_nano_device_attention(ifn_nano_device_history *, size_t mixer,
                                     const ifn_nano_attention_source *, const float *input,
                                     ifn_nano_attention_scratch *, ifn_nano_scaled_scratch *,
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
                                     const float *rows, const float *factors, float *mixed,
#endif
                                     ifn_nano_attention_status *result);
#endif
