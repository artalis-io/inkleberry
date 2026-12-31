/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_DEVICE_LANE_H
#define IFN_NANO_DEVICE_LANE_H
#include "forward.h"
#ifdef IFN_PARITY_CONTROL
#include "engine/ordered/replay.h"
#endif

/* Embedded by one exclusive caller. Borrow admitted text, active device
 * scope and non-default stream through successful close. Zero-initialize
 * before prepare. Retain the lane on any failure until close succeeds. */
typedef struct {
    const ifn_nano_text *text;
    ifn_nano_device_history history;
    ifn_nano_device_work *work;
    ifn_nano_device_status status;
#ifdef IFN_PARITY_CONTROL
    ifn_ordered_replay parity[2];
    bool decode;
#endif
} ifn_nano_device_lane;

/* Observer receives borrowed device spans for one block, in stream order.
 * Only the active mixer and applicable feed fields are defined. No reentry. */
typedef ifn_status (*ifn_nano_device_observer)(void *, const ifn_nano_device_lane *,
                                               const ifn_nano_block *, size_t mixer);

ifn_status ifn_nano_device_prepare(ifn_nano_device_lane *, const ifn_nano_text *,
                                   const ifn_device_backend *, void *stream, size_t limit,
                                   int32_t (*fill)(void *, int32_t, size_t, void *));
ifn_status ifn_nano_device_prepare_sized(ifn_nano_device_lane *, const ifn_nano_text *,
                                         size_t capacity, const ifn_device_backend *, void *stream,
                                         size_t limit,
                                         int32_t (*fill)(void *, int32_t, size_t, void *));
ifn_status ifn_nano_device_close(ifn_nano_device_lane *);
/* Omit logits for prefill. Discard partial output on failure. Token state
 * advances only on success. Reset with ifn_nano_history_reset between prompts. */
ifn_status ifn_nano_device_step(ifn_nano_device_lane *, uint32_t token, float *logits, size_t count,
                                bool (*cancel)(void *), void *context, ifn_nano_device_observer,
                                void *opaque);
#ifdef IFN_DEVICE_GREEDY_CONTROL
/* A null winner requests prefill only. Publish the first maximum only
 * after finite validation, cancellation checks and history commit. */
ifn_status ifn_nano_device_greedy(ifn_nano_device_lane *, uint32_t token, unsigned *winner,
                                  bool (*cancel)(void *), void *context);
#endif
#endif
