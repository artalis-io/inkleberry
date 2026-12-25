/* SPDX-License-Identifier: Apache-2.0
 * Diagnostic translation unit only. Wrap the synchronous worker entry points
 * without adding timers or instrumentation flags to the pilot library. */
#define _POSIX_C_SOURCE 200809L
#define ifn_small_worker_step ifn_untraced_step
#define ifn_small_worker_image ifn_untraced_image
#include "../../experimental/small/host/worker.c"
#undef ifn_small_worker_image
#undef ifn_small_worker_step
#include <inttypes.h>
#include <time.h>

typedef struct {
    uint64_t ns, uploads, bytes;
} ifn_trace_sample;

static ifn_trace_sample ifn_sample_worker(const ifn_small_worker *worker) {
    const ifn_stripe *s = worker->engine.stripe;
    struct timespec t;
    uint64_t ns =
        clock_gettime(CLOCK_MONOTONIC, &t) ? 0 : (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
    return (ifn_trace_sample){ns, s[0].uploads + s[1].uploads, s[0].bytes + s[1].bytes};
}

static void ifn_trace_forward(ifn_trace_sample a, ifn_trace_sample b, size_t n, int32_t token) {
    if (a.ns && b.ns > a.ns)
        fprintf(stderr, "sv5 %zu %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRId32 "\n", n, b.ns - a.ns,
                b.uploads - a.uploads, b.bytes - a.bytes, token);
}

ifn_status ifn_small_worker_step(ifn_small_worker *worker, const int32_t *ids, size_t n,
                                 int32_t *out, bool (*cancelled)(void *), void *context) {
    ifn_trace_sample a = ifn_sample_worker(worker);
    ifn_status rc = ifn_untraced_step(worker, ids, n, out, cancelled, context);
    if (!rc)
        ifn_trace_forward(a, ifn_sample_worker(worker), n, *out);
    return rc;
}

ifn_status ifn_small_worker_image(ifn_small_worker *worker, const int32_t *ids, size_t n,
                                  const ifn_vision_request_image *image, const ifn_options *staging,
                                  int32_t *out, bool (*cancelled)(void *), void *context) {
    ifn_trace_sample a = ifn_sample_worker(worker);
    ifn_status rc = ifn_untraced_image(worker, ids, n, image, staging, out, cancelled, context);
    if (!rc)
        ifn_trace_forward(a, ifn_sample_worker(worker), n, *out);
    return rc;
}
