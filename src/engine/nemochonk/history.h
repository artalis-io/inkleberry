/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_DEVICE_HISTORY_H
#define IFN_NANO_DEVICE_HISTORY_H
#include "device_backend.h"
#ifdef IFN_FIXED_REPLAY_CONTROL
#include "core/ordered/sparse_types.h"
#endif
#include "state_layout.h"

/* Ordered profile stores dequantized FP32 cache rows. The state payload
 * of one GDP mixer is three history rows followed by 24 recurrent heads. */
typedef struct {
    ifn_state_region keys, values, index;
} ifn_nano_cache_layout;

typedef struct {
    ifn_state_region bank[2];
    ifn_nano_cache_layout cache[8];
    size_t stride, capacity, bytes;
} ifn_nano_history_plan;

ifn_status ifn_nano_plan_history(size_t context, size_t limit, ifn_nano_history_plan *out);

/* Embedded in one exclusive session. The caller holds the active device
 * scope and supplies the existing stream and ifn_cuda_memset_async operation.
 * Zero initialize before prepare. On any failure retain until close succeeds.
 * Only release the parent stream and device after successful close. */
typedef struct {
    ifn_nano_history_plan plan;
    ifn_device_backend memory;
    void *stream, *base;
    int32_t (*fill)(void *, int32_t, size_t, void *);
    size_t position;
    unsigned staged_rows;
    bool ready;
#ifdef IFN_PARITY_CONTROL
    const float *params;
#ifdef IFN_FIXED_REPLAY_CONTROL
    const ifn_step_control *control;
#endif
#endif
#ifdef IFN_GDP_FUSE_CONTROL
    bool capture_conv; /* Per-step observer requests the convolution row. */
#endif
} ifn_nano_device_history;

ifn_status ifn_nano_history_prepare(ifn_nano_device_history *, size_t context, size_t limit,
                                    const ifn_device_backend *, void *stream,
                                    int32_t (*fill)(void *, int32_t, size_t, void *));
ifn_status ifn_nano_history_reset(ifn_nano_device_history *);
/* Borrow disjoint mixer spans until finish, reset or close. The caller
 * must fully overwrite next before publishing the token. */
ifn_status ifn_nano_history_gdp(const ifn_nano_device_history *, size_t mixer, size_t bytes,
                                const void **current, void **next);
/* Advance only after successful synchronization. Discard on cancellation,
 * overwriting the unpublished bank and current cache row on retry. */
ifn_status ifn_nano_history_finish(ifn_nano_device_history *, bool (*cancel)(void *), void *);
/* Only for the lane which already synchronized and validated this token.
 * No work may be queued between that fence and publication. */
ifn_status ifn_nano_history_publish_synced(ifn_nano_device_history *, bool (*cancel)(void *),
                                           void *);
ifn_status ifn_nano_history_close(ifn_nano_device_history *);
#endif
