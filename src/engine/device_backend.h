/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_DEVICE_BACKEND_H
#define IFN_DEVICE_BACKEND_H
#include <stddef.h>

/* Borrowed context and opaque handles. The owner initializes scope.device
 * to -1. A captured device requires leave even if entry subsequently fails.
 * Leave restores both the previous device and the caller's driver context. */
typedef struct {
    int device;
    void *context;
} ifn_device_scope;

enum { IFN_COPY_H2D, IFN_COPY_D2H, IFN_COPY_D2D };

/* Copy this table by value. Its context must outlive the last cleanup retry.
 * H2D completes before successful return (the host input may be temporary).
 * D2H and D2D are stream ordered. Owners synchronize before reuse or release.
 * Operations return zero or the backend error. No implicit device ownership. */
typedef struct {
    void *context;
    int (*enter)(void *, int, ifn_device_scope *);
    int (*leave)(void *, const ifn_device_scope *);
    int (*available)(void *, size_t *);
    int (*allocate)(void *, void **, size_t);
    int (*release)(void *, void *);
    int (*stream_create)(void *, void **);
    int (*stream_destroy)(void *, void *);
    int (*sync)(void *, void *);
    int (*copy)(void *, void *, const void *, size_t, int, void *);
} ifn_device_backend;

/* Optional session operations for pinned results and completion events.
 * Use the device backend's borrowed context. Recording is stream ordered.
 * Waiting covers work through the record, not later submissions. */
typedef struct {
    int (*pinned_allocate)(void *, void **, size_t);
    int (*pinned_release)(void *, void *);
    int (*event_create)(void *, void **);
    int (*event_destroy)(void *, void *);
    int (*event_record)(void *, void *, void *);
    int (*event_wait)(void *, void *);
} ifn_completion_backend;

/* Bound once under the image lock. The session owns its handles and retains
 * the image through the final cleanup retry to keep the context alive. */
typedef struct {
    ifn_device_backend backend;
    ifn_completion_backend completion;
    int ordinal;
} ifn_session_device;
#endif
