/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ROUTE_STEP_H
#define IFN_NANO_ROUTE_STEP_H
#include <stdbool.h>
#if defined(IFN_MX4_SUBGROUP_CONTROL) && !defined(__cplusplus)
#include <stdalign.h>
#endif
#include "device_backend.h"
#include "model/nemochonk/text.h"
#include "core/ordered/route_types.h"

/* One reusable device scratch span for serial execution. The caller
 * supplies a normalized device input, an admitted block and writable
 * host route metadata. Keep spans alive until synchronized even on error.
 * Only the route readback synchronizes explicitly. Discard all outputs on
 * error and invalidate the session on device failure. */
typedef struct {
    float logits[512], bias[512];
    ifn_route_work work;
    uint16_t gate[512][3072], down[768][3072];
#ifdef IFN_MX4_SUBGROUP_CONTROL
    /* Both activation vectors and the following weight tile use 128-bit loads. */
    alignas(16) float latent[768];
#else
    float latent[768];
#endif
    float hidden[4096], rows[10 * 768], sum[768];
    uint8_t weights[4096 * 768 / 2], scales[4096 * 768 / 32];
#ifdef IFN_EXPERT_A8_CONTROL
    float rounded_latent[768];
    uint8_t activation_scales[4096 / 32];
#endif
} ifn_nano_route_scratch;

ifn_status ifn_nano_route_step(const ifn_device_backend *, void *stream,
                               const ifn_nano_checkpoint *, const ifn_nano_block *,
                               const float *input, ifn_nano_route_scratch *, ifn_route_work *host,
                               bool (*cancel)(void *), void *context);
#endif
