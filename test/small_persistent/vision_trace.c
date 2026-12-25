/* SPDX-License-Identifier: Apache-2.0
 * Diagnostic translation unit only. Wrap the synchronous worker entry points
 * without adding timers or instrumentation flags to the pilot library. */
#define _POSIX_C_SOURCE 200809L
#ifdef IFN_SMALL_CACHE_CAPTURE
#include <stdbool.h>
#include <stdio.h>

/* One private log record per layer. Capture the full pick order before
 * deduplication. Never use this build for timing or ordinary serving. */
static int ifn_record_picks(int layer, const int *ids, int count, bool prompt) {
    static const char digits[] = "0123456789abcdef";
    char block[3 * 256];
    if (count < 1 || count > 8192 * 8)
        return -1;
    flockfile(stderr);
    bool failed = fprintf(stderr, "sv11 %d %d ", layer, prompt) < 0;
    for (int i = 0; !failed && i < count;) {
        size_t used = 0;
        while (i < count && used < sizeof block) {
            unsigned id = (unsigned)ids[i++];
            if (id >= 384) {
                failed = true;
                break;
            }
            block[used++] = digits[id >> 8];
            block[used++] = digits[(id >> 4) & 15];
            block[used++] = digits[id & 15];
        }
        if (fwrite(block, 1, used, stderr) != used)
            failed = true;
    }
    if (fputc('\n', stderr) == EOF)
        failed = true;
    funlockfile(stderr);
    return failed ? -1 : 0;
}
#endif
#define ifn_small_worker_step ifn_untraced_step
#define ifn_small_worker_image ifn_untraced_image
#include "../../experimental/small/host/worker.c"
#undef ifn_small_worker_image
#undef ifn_small_worker_step
#include <inttypes.h>
#include <time.h>

typedef struct {
    uint64_t ns, uploads, bytes, clock[2];
} ifn_trace_sample;

static ifn_trace_sample ifn_sample_worker(const ifn_small_worker *worker) {
    const ifn_stripe *s = worker->engine.stripe;
    struct timespec t;
    uint64_t ns =
        clock_gettime(CLOCK_MONOTONIC, &t) ? 0 : (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
    return (ifn_trace_sample){
        ns, s[0].uploads + s[1].uploads, s[0].bytes + s[1].bytes, {s[0].clock, s[1].clock}};
}

#ifdef IFN_SMALL_RETENTION_TRACE
/* Each stripe advances its own clock on first use of a layer/expert in a
 * step. Eviction clears live but leaves the timestamp. Sample after both
 * stripes join, outside the timed interval. Low nibble is experts 0..3. */
static void ifn_trace_sets(const ifn_small_worker *worker, const ifn_trace_sample *before) {
    _Static_assert(IFN_SMALL_EXPERTS % 4 == 0, "packed expert groups");

    enum { digits = IFN_SMALL_LAYERS * IFN_SMALL_EXPERTS / 4 };

    char used[digits + 1], live[digits + 1];
    size_t index = digits;
    used[index] = live[index] = 0;
    for (int l = 0; l < IFN_SMALL_LAYERS; ++l) {
        for (int e = 0; e < IFN_SMALL_EXPERTS; e += 4) {
            unsigned demand = 0, resident = 0;
            for (int j = 0; j < 4; ++j) {
                unsigned g = j & 1;
                const ifn_stripe *s = &worker->engine.stripe[g];
                if (s->stamp[l][e + j] > before->clock[g])
                    demand |= 1u << j;
                if (s->live[l][e + j])
                    resident |= 1u << j;
            }
            --index;
            used[index] = "0123456789abcdef"[demand];
            live[index] = "0123456789abcdef"[resident];
        }
    }
    fprintf(stderr, "sv6 %s %s\n", used, live);
}
#endif

static void ifn_trace_forward(const ifn_small_worker *worker, ifn_trace_sample a, size_t n,
                              int32_t token) {
    ifn_trace_sample b = ifn_sample_worker(worker);
#ifdef IFN_SMALL_RETENTION_TRACE
    ifn_trace_sets(worker, &a);
#endif
    if (a.ns && b.ns > a.ns)
        fprintf(stderr, "sv5 %zu %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRId32 "\n", n, b.ns - a.ns,
                b.uploads - a.uploads, b.bytes - a.bytes, token);
}

ifn_status ifn_small_worker_step(ifn_small_worker *worker, const int32_t *ids, size_t n,
                                 int32_t *out, bool (*cancelled)(void *), void *context) {
    ifn_trace_sample a = ifn_sample_worker(worker);
    ifn_status rc = ifn_untraced_step(worker, ids, n, out, cancelled, context);
    if (!rc)
        ifn_trace_forward(worker, a, n, *out);
    return rc;
}

ifn_status ifn_small_worker_image(ifn_small_worker *worker, const int32_t *ids, size_t n,
                                  const ifn_vision_request_image *image, const ifn_options *staging,
                                  int32_t *out, bool (*cancelled)(void *), void *context) {
    ifn_trace_sample a = ifn_sample_worker(worker);
    ifn_status rc = ifn_untraced_image(worker, ids, n, image, staging, out, cancelled, context);
    if (!rc)
        ifn_trace_forward(worker, a, n, *out);
    return rc;
}
