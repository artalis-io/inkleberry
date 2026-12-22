/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "device_cuda.h"
#include "cuda_abi.h"

static int ifn_device_cuda_local_enter(void *c, int d, ifn_device_scope *old) {
    (void)c;
    return ifn_cuda_enter(d, old);
}

static int ifn_device_cuda_local_leave(void *c, const ifn_device_scope *d) {
    (void)c;
    return ifn_cuda_leave(d);
}

static int ifn_device_cuda_local_available(void *c, size_t *n) {
    (void)c;
    return ifn_cuda_available(n);
}

static int ifn_device_cuda_local_allocate(void *c, void **p, size_t n) {
    (void)c;
    return ifn_cuda_malloc(p, n);
}

static int ifn_device_cuda_local_release(void *c, void *p) {
    (void)c;
    return ifn_cuda_free(p);
}

static int ifn_device_cuda_local_stream_create(void *c, void **p) {
    (void)c;
    return ifn_cuda_stream_create(p);
}

static int ifn_device_cuda_local_stream_destroy(void *c, void *p) {
    (void)c;
    return ifn_cuda_stream_destroy(p);
}

static int ifn_device_cuda_local_sync_stream(void *c, void *s) {
    (void)c;
    return ifn_cuda_stream_sync(s);
}

static int ifn_device_cuda_local_copy(void *c, void *out, const void *in, size_t n, int kind,
                                      void *s) {
    (void)c;
    /* H2D can borrow stack-derived scales; completion before return is required. */
    switch (kind) {
    case IFN_COPY_H2D: {
        int rc = ifn_cuda_memcpy_h2d_async(out, in, n, s);
        return rc ? rc : ifn_cuda_stream_sync(s);
    }
    case IFN_COPY_D2H:
        return ifn_cuda_memcpy_d2h_async(out, in, n, s);
    case IFN_COPY_D2D:
        return ifn_cuda_memcpy_d2d_async(out, in, n, s);
    default:
        return -1;
    }
}

ifn_device_backend ifn_cuda_device_backend(void) {
    return (ifn_device_backend){.enter = ifn_device_cuda_local_enter,
                                .leave = ifn_device_cuda_local_leave,
                                .available = ifn_device_cuda_local_available,
                                .allocate = ifn_device_cuda_local_allocate,
                                .release = ifn_device_cuda_local_release,
                                .stream_create = ifn_device_cuda_local_stream_create,
                                .stream_destroy = ifn_device_cuda_local_stream_destroy,
                                .sync = ifn_device_cuda_local_sync_stream,
                                .copy = ifn_device_cuda_local_copy};
}
