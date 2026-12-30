/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_BRANCH_H
#define IFN_ORDERED_BRANCH_H
#include "engine/device_backend.h"

/* Private ordered backend binding. Host completion waits cannot queue a
 * device dependency. Both operations use the current device scope. */
ifn_completion_backend ifn_checked_completion(void);
int ifn_checked_stream_wait(void *stream, void *event);

/* Single owner. Borrow the primary stream and backend context through
 * close. Zero initialize and retry close after any partial failure.
 * Each successful fork must join before consumption on the primary.
 * Drain both streams before reuse on error or cancellation. */
typedef struct {
    void *stream, *start, *done;
} ifn_ordered_branch;

int ifn_ordered_branch_open(ifn_ordered_branch *, const ifn_device_backend *);
int ifn_ordered_branch_fork(const ifn_ordered_branch *, const ifn_device_backend *, void *primary);
int ifn_ordered_branch_join(const ifn_ordered_branch *, const ifn_device_backend *, void *primary);
int ifn_ordered_branch_drain(const ifn_ordered_branch *, const ifn_device_backend *, void *primary);
int ifn_ordered_branch_close(ifn_ordered_branch *, const ifn_device_backend *, void *primary);
#endif
