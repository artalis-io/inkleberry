/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Link the device adapter against resource calls alone, without model kernels. */
#include "device_cuda.h"
#include "cuda_abi.h"
#include <stdio.h>
#define IFN_DEVICE_CHECK(x)                                                                        \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "device:%d: %s\n", __LINE__, #x);                                      \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int ifn_stream, ifn_src, ifn_dst, ifn_syncs, ifn_submissions;
static int ifn_direction, ifn_submit_error, ifn_sync_error;

int ifn_cuda_enter(int device, ifn_device_scope *old) {
    old->device = 7;
    old->context = &ifn_src;
    return device == 2 ? 19 : -1;
}

int ifn_cuda_leave(const ifn_device_scope *old) {
    return old->device == 7 && old->context == &ifn_src ? 0 : -1;
}

int ifn_cuda_available(size_t *n) {
    *n = 64;
    return 0;
}

int32_t ifn_cuda_malloc(void **p, size_t n) {
    *p = &ifn_dst;
    return n == sizeof ifn_dst ? 0 : -1;
}

int32_t ifn_cuda_free(void *p) {
    return p == &ifn_dst ? 0 : -1;
}

int32_t ifn_cuda_stream_create(void **s) {
    *s = &ifn_stream;
    return 0;
}

int32_t ifn_cuda_stream_destroy(void *s) {
    return s == &ifn_stream ? 0 : -1;
}

int32_t ifn_cuda_stream_sync(void *s) {
    ifn_syncs++;
    return s == &ifn_stream && ifn_submissions ? ifn_sync_error : -1;
}

static int32_t ifn_submit(int direction, void *out, const void *in, size_t n, void *s) {
    ifn_direction = direction;
    ifn_submissions++;
    return out == &ifn_dst && in == &ifn_src && n == sizeof ifn_src && s == &ifn_stream
               ? ifn_submit_error
               : -1;
}

int32_t ifn_cuda_memcpy_h2d_async(void *out, const void *in, size_t n, void *s) {
    return ifn_submit(IFN_COPY_H2D, out, in, n, s);
}

int32_t ifn_cuda_memcpy_d2h_async(void *out, const void *in, size_t n, void *s) {
    return ifn_submit(IFN_COPY_D2H, out, in, n, s);
}

int32_t ifn_cuda_memcpy_d2d_async(void *out, const void *in, size_t n, void *s) {
    return ifn_submit(IFN_COPY_D2D, out, in, n, s);
}

static int ifn_event, ifn_pinned, ifn_recorded;

int32_t ifn_cuda_malloc_host_pinned(void **out, size_t bytes, uint8_t mapped) {
    if (mapped || bytes != sizeof ifn_pinned)
        return -1;
    *out = &ifn_pinned;
    return 0;
}

int32_t ifn_cuda_free_host(void *p) {
    return p == &ifn_pinned ? 0 : -1;
}

int32_t ifn_cuda_event_create(void **out, uint8_t disable_timing) {
    if (disable_timing != 1)
        return -1;
    *out = &ifn_event;
    return 0;
}

int32_t ifn_cuda_event_record(void *event, void *stream) {
    if (event != &ifn_event || stream != &ifn_stream)
        return -1;
    ifn_recorded = 1;
    return 0;
}

int32_t ifn_cuda_event_sync(void *event) {
    return event == &ifn_event && ifn_recorded ? ifn_sync_error : -1;
}

int32_t ifn_cuda_event_destroy(void *event) {
    return event == &ifn_event ? 0 : -1;
}

int main(void) {
    ifn_device_backend b = ifn_cuda_device_backend();
    void *s = NULL, *p = NULL;
    size_t n = 0;
    ifn_device_scope old = {-1, NULL};
    IFN_DEVICE_CHECK(b.enter(b.context, 2, &old) == 19 && !b.leave(b.context, &old));
    IFN_DEVICE_CHECK(!b.available(b.context, &n) && n == 64);
    IFN_DEVICE_CHECK(!b.allocate(b.context, &p, sizeof ifn_dst) && !b.stream_create(b.context, &s));
#define IFN_TEST_COPY(kind) b.copy(b.context, p, &ifn_src, sizeof ifn_src, kind, s)
    IFN_DEVICE_CHECK(!IFN_TEST_COPY(IFN_COPY_H2D) && ifn_direction == IFN_COPY_H2D &&
                     ifn_syncs == 1);
    ifn_sync_error = 33;
    IFN_DEVICE_CHECK(IFN_TEST_COPY(IFN_COPY_H2D) == 33 && ifn_syncs == 2);
    ifn_submit_error = 44;
    IFN_DEVICE_CHECK(IFN_TEST_COPY(IFN_COPY_H2D) == 44 && ifn_syncs == 2);
    ifn_submit_error = 0;
    IFN_DEVICE_CHECK(!IFN_TEST_COPY(IFN_COPY_D2H) && ifn_direction == IFN_COPY_D2H);
    IFN_DEVICE_CHECK(!IFN_TEST_COPY(IFN_COPY_D2D) && ifn_direction == IFN_COPY_D2D);
    IFN_DEVICE_CHECK(IFN_TEST_COPY(-1) && ifn_submissions == 5 && ifn_syncs == 2);
    ifn_completion_backend c = ifn_cuda_completion_backend();
    void *pinned = NULL, *event = NULL;
    IFN_DEVICE_CHECK(!c.pinned_allocate(b.context, &pinned, sizeof ifn_pinned));
    IFN_DEVICE_CHECK(!c.event_create(b.context, &event));
    IFN_DEVICE_CHECK(!c.event_record(b.context, event, s));
    IFN_DEVICE_CHECK(c.event_wait(b.context, event) == 33 && ifn_syncs == 2);
    ifn_sync_error = 0;
    IFN_DEVICE_CHECK(!c.event_wait(b.context, event) && ifn_syncs == 2);
    IFN_DEVICE_CHECK(!c.event_destroy(b.context, event) && !c.pinned_release(b.context, pinned));
    IFN_DEVICE_CHECK(!b.sync(b.context, s) && !b.stream_destroy(b.context, s) &&
                     !b.release(b.context, p));
    return 0;
}
