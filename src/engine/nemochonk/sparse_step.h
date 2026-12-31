/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_SPARSE_STEP_H
#define IFN_NANO_SPARSE_STEP_H
#include "history.h"
#include "engine/ordered/sparse.h"
/* Supply dequantized rows, or pre-conversion rows in the fused FP8
 * trial which converts the observer buffers in place and emits nine scales.
 * Only the current position is writable.
 * A cancelled token is retried at the same position. Borrow all spans
 * through synchronization and check work.invalid before finish. */
ifn_status ifn_nano_stage_row(ifn_nano_device_history *, size_t mixer,
#ifdef IFN_FP8_STAGE_CONTROL
                              float *index, float *key, float *value, float *iq, uint8_t *scales
#else
                              const float *index, const float *key, const float *value
#endif
);
ifn_status ifn_nano_sparse_step(ifn_nano_device_history *, size_t mixer, const float *iq,
                                const float *weights, const float *q, ifn_sparse_work *,
                                float *out);
#endif
