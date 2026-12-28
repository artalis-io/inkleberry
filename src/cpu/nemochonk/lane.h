/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_LANE_H
#define IFN_NANO_LANE_H
#include "attention.h"
#include "block.h"
#include "mixer.h"

typedef struct ifn_nano_lane ifn_nano_lane;

/* Optional synchronous qualification observer. All spans expire on return.
 * Only the active mixer and applicable feed fields are defined. No reentry. */
typedef struct {
    const ifn_nano_block *block;
    const float *input, *update;
    const ifn_nano_workspace *gdp;
    const ifn_nano_query *query;
    const ifn_nano_history *next;
    const ifn_nano_cache *cache;
    const ifn_nano_feed *feed;
    const ifn_nano_streams *streams;
} ifn_nano_trace;

typedef ifn_status (*ifn_nano_observe_fn)(void *, const ifn_nano_trace *);

/* Single owner. Borrow the admitted checkpoint and allocator context through
 * destroy. Reset hides all old rows. A failed token never advances history.
 * Omit logits for prefill. Discard partial logits on failure. */
ifn_status ifn_nano_lane_create(const ifn_nano_checkpoint *, const ifn_options *, ifn_nano_lane **);
/* Bound storage to the requested session within the admitted maximum. */
ifn_status ifn_nano_lane_create_sized(const ifn_nano_checkpoint *, size_t capacity,
                                      const ifn_options *, ifn_nano_lane **);
void ifn_nano_lane_destroy(ifn_nano_lane *);
void ifn_nano_lane_reset(ifn_nano_lane *);
size_t ifn_nano_lane_position(const ifn_nano_lane *);
ifn_status ifn_nano_step(ifn_nano_lane *, uint32_t token, float *logits, size_t count,
                         bool (*cancelled)(void *), void *context, ifn_nano_observe_fn, void *);
#endif
