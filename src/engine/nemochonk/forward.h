/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_FORWARD_H
#define IFN_NANO_FORWARD_H
#include "attention_step.h"
#include "gdp_step.h"
#include "residual_step.h"
#include "route_step.h"

/* Serial control profile. One session allocation, reusing matrix staging
 * across layers. This type describes device memory only. */
typedef struct {
#ifdef IFN_NANO_RESIDENT_OUTPUT
    /* Read-only after prepare. A multiple of the device allocation alignment. */
    uint16_t output[262144][3072];
#endif
    ifn_nano_gdp_matrices matrices;
    ifn_gdp_coefficients coefficients;
    ifn_gdp_input projected;
    ifn_gdp_result recurrent;
    ifn_nano_attention_scratch attention;
    ifn_nano_residual_scratch residual;
    ifn_nano_scaled_scratch scaled;
    ifn_nano_route_scratch experts;
    ifn_nano_dense_scratch dense;
    ifn_nano_device_rows rows, mixed;
    float input[3072], update[3072], feed[3072], shortcut[3072], normalized[768], routed[3072];
    float logits[262144];
    unsigned invalid;
} ifn_nano_device_work;

/* Host-side status destinations must outlive completion on the stream. */
typedef struct {
    ifn_nano_attention_status attention;
    ifn_route_work route;
    unsigned invalid;
} ifn_nano_device_status;

/* Advance the active mixer into unpublished session history. The caller
 * supplies the mixer index within its kind. No token publication here. */
ifn_status ifn_nano_device_block(ifn_nano_device_history *, const ifn_nano_checkpoint *,
                                 const ifn_nano_block *, size_t mixer, ifn_nano_device_work *,
                                 ifn_nano_device_status *, bool (*cancel)(void *), void *);
#endif
