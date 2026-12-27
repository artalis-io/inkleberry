/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_RESIDUAL_STEP_H
#define IFN_NANO_RESIDUAL_STEP_H
#include "history.h"
#include "model/nemochonk/text.h"

/* Session-owned device staging. Operations share the history stream.
 * Input rows, outputs and scratch stay live through synchronization.
 * Write supports in-place replacement. Discard results on errors. */
typedef struct {
    uint16_t row[3072], read[3], write[3], retention[3];
} ifn_nano_residual_scratch;

typedef struct {
    float data[3 * 3072];
} ifn_nano_device_rows;

ifn_status ifn_nano_device_embed(ifn_nano_device_history *, const ifn_nano_text *, uint32_t,
                                 ifn_nano_residual_scratch *, ifn_nano_device_rows *);
ifn_status ifn_nano_device_read(ifn_nano_device_history *, const ifn_nano_connection *,
                                ifn_nano_residual_scratch *, const ifn_nano_device_rows *, float *);
ifn_status ifn_nano_device_write(ifn_nano_device_history *, const ifn_nano_connection *,
                                 ifn_nano_residual_scratch *, const ifn_nano_device_rows *,
                                 const float *, const float *, ifn_nano_device_rows *);
#endif
