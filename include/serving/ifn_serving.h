/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SERVING_H
#define IFN_SERVING_H
#include <ifn_infer.h>
#include <ifn_infer_batch.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Experimental, separate static library. Not an extension of provider ABI 1.1.
 * POSIX implementation; no HTTP, event loop or worker threads are created.
 * Non-worker functions belong to one serialized caller loop. */
typedef struct ifn_serving ifn_serving;
typedef struct ifn_serving_result ifn_serving_result;
typedef uint32_t ifn_serving_status;

enum {
    IFN_SERVING_OK,
    IFN_SERVING_INVALID,
    IFN_SERVING_MEMORY,
    IFN_SERVING_NOT_READY,
    IFN_SERVING_GLOBAL_FULL,
    IFN_SERVING_PRINCIPAL_FULL,
    IFN_SERVING_STALE,
    IFN_SERVING_BUSY,
    IFN_SERVING_EMPTY,
    IFN_SERVING_SMALL_BUFFER,
    IFN_SERVING_PROVIDER_ERROR,
    IFN_SERVING_TOO_LATE
};

enum {
    IFN_SERVING_REASON_NONE,
    IFN_SERVING_REASON_CANCEL,
    IFN_SERVING_REASON_DEADLINE,
    IFN_SERVING_REASON_BACKPRESSURE,
    IFN_SERVING_REASON_SHUTDOWN,
    IFN_SERVING_REASON_PROVIDER,
    IFN_SERVING_REASON_NOTIFY,
    IFN_SERVING_REASON_REJECTED
};

typedef struct {
    uint32_t slot;
    uint64_t generation;
} ifn_serving_id;

enum { IFN_SERVING_LATENCY = 0, IFN_SERVING_THROUGHPUT = 1 };

typedef struct {
    size_t struct_size;
    uint32_t retained, queued, per_principal, ring_slots, event_bytes;
    size_t max_envelope_bytes;
    uint64_t queue_wait_ns;
    /* Allocator returns max_align_t-aligned storage; context outlives destruction. */
    ifn_infer_allocator allocator;
    /* Thread-safe, nonblocking monotonic nanoseconds; shared origin on loop/worker. */
    uint64_t (*now_ns)(void *);
    /* Nonblocking hint only; 0 succeeds. May coalesce, must not reenter core.
     * Context survives worker join and notification retirement. */
    int (*notify)(void *);
    void *context;
    /* Optional loop-only retirement notification, after cleanup/accounting and
     * before owner release. Borrowed result; nonblocking, must not reenter core. */
    void (*retired)(void *, ifn_serving_id, const ifn_serving_result *);
    /* Opt-in: worker derives scope only from the copied trusted principal. */
    uint32_t prefix_cache;
    /* Process policy is fixed before admission. Throughput requires the optional
     * explicit-profile provider. It never falls back to singleton maths.
     * Wait for a second FIFO request at most this long (0..100ms); no wait in
     * latency mode. Each member retires independently of the shared owner. */
    uint32_t policy;
    uint64_t cohort_wait_ns;
    /* Opt-in throughput refill through optional provider ID6. Sequential prefill
     * pauses peers; queue selection remains on the serialized caller loop. */
    uint32_t refill;
    /* Opt-in ID7 bounded prefill; requires refill. Ready decode precedes one
     * round-robin prompt slice per boundary. No numerical-policy fallback. */
    uint32_t prefill_slices;
    /* Required for throughput, empty for latency. Opaque printable ASCII identity,
     * at most 64 bytes plus NUL; copied with config and matched to capabilities.
     * Only the composition root knows its model-specific meaning. */
    char execution_profile[65];
} ifn_serving_config;

typedef struct {
    const ifn_infer_input_v1 *input;
    const ifn_infer_request_config_v1 *request;
    void *owner;
    ifn_infer_release_fn release;
    size_t owned_bytes;
    ifn_infer_bytes principal;
    uint64_t deadline_ns;
    /* Optional bounded input preparation on the worker, before native create.
     * May populate preallocated owned input storage, not network state. */
    ifn_status (*prepare)(void *, ifn_infer_error_v1 *);
} ifn_serving_envelope;

/* Caller constructs a fully owned, immutable envelope, including every nested
 * message/stop/extension span. It must not borrow HTTP/parser/stack storage.
 * submit copies this descriptor and principal, not its pointed-to graph.
 * On success owner/release transfer until retirement; on failure caller retains
 * them. release runs once on the loop; allocator/release/notify cannot reenter.
 * Text chat and explicitly opted-in raw-token requests are admitted; cache_scope must be empty (the
 * worker supplies it when prefix_cache is enabled).
 * Prefix-enabled envelopes require the current exact request-record size so
 * unknown input tails cannot be lost when deriving the local configuration. */
struct ifn_serving_result {
    uint32_t reason, native_called, native_finish, cleanup_complete;
    ifn_status native_status, close_status, cancel_status;
    uint64_t input_tokens, generated_tokens, reused_tokens;
    /* Copied diagnostics, never native spans. Timings use the shared monotonic clock. */
    uint64_t queue_ns, first_output_ns, run_ns, decode_ns;
    uint32_t first_output, decode_valid, usage_valid;
    ifn_infer_error_v1 error, cleanup_error, cancel_error; /* owned fixed-size copies */
};

/* Loop-owned, fixed-cardinality metrics. Counters/sums saturate instead of wrapping.
 * Outcomes/tokens/timings are accounted once, at final native/transport retirement.
 * First output is admission -> first copied visible event, not socket delivery.
 * Decode time/tokens use matched, valid public-provider run minus prefill timing. */
#define IFN_SERVING_METRIC_BUCKETS 8
#define IFN_SERVING_OUTCOMES (IFN_SERVING_REASON_REJECTED + 1)

typedef struct {
    uint64_t count, sum_ns, buckets[IFN_SERVING_METRIC_BUCKETS]; /* cumulative */
} ifn_serving_histogram;

typedef struct {
    uint32_t ready, active, queued, retained, queue_capacity, retained_capacity;
    uint64_t admitted, retired, outcomes[IFN_SERVING_OUTCOMES];
    uint64_t input_tokens, generated_tokens, decode_tokens, decode_ns;
    ifn_serving_histogram queue_wait, first_output, run;
    uint64_t prefix_reused_tokens, prefix_reuse_requests;
    uint32_t prefix_cache_enabled, refill_enabled, prefill_slices_enabled;
    uint64_t prefill_slices[2];
    uint64_t refill_admissions[2]; /* successful ID6 admissions, fixed-cardinality slots */
} ifn_serving_metrics;

/* Bucket upper bound; UINT64_MAX is +Inf. Invalid index also returns +Inf. */
uint64_t ifn_serving_histogram_bound_ns(unsigned);
ifn_serving_status ifn_serving_metrics_get(const ifn_serving *, ifn_serving_metrics *);

ifn_serving_status ifn_serving_create(const ifn_serving_config *, ifn_serving **);
/* Loop only. Requires unbound/joined worker, no retained jobs or pending hints.
 * Failure keeps the object alive. Caller retires external watcher callbacks. */
ifn_serving_status ifn_serving_destroy(ifn_serving **);
int ifn_serving_ready(const ifn_serving *);
/* Nonzero once a bound worker's session is unusable; there is no recovery. */
int ifn_serving_failed(const ifn_serving *);
ifn_serving_status ifn_serving_submit(ifn_serving *, const ifn_serving_envelope *,
                                      ifn_serving_id *);
ifn_serving_status ifn_serving_dispatch(ifn_serving *, ifn_serving_id *);
/* Initialize an optional error output with IFN_INFER_INIT before calling. */
ifn_serving_status ifn_serving_cancel(ifn_serving *, ifn_serving_id, uint32_t reason,
                                      uint32_t *native_disposition, ifn_infer_error_v1 *);
void ifn_serving_tick(ifn_serving *);
void ifn_serving_shutdown(ifn_serving *);
/* Read copies one complete chunk; SMALL_BUFFER leaves it queued and reports
 * required bytes. Sequence is provider sequence, starting at zero. */
ifn_serving_status ifn_serving_read(ifn_serving *, ifn_serving_id, void *, size_t, size_t *,
                                    uint32_t *kind, uint64_t *sequence);
ifn_serving_status ifn_serving_result_get(ifn_serving *, ifn_serving_id, ifn_serving_result *);
/* Detach transport, discard output. Reclaim after this member's native retirement
 * and request close; the shared cohort owner can outlive it. Poll performs later
 * reclamation. IDs, not job pointers, may survive slot reuse. */
ifn_serving_status ifn_serving_retire(ifn_serving *, ifn_serving_id);
void ifn_serving_poll(ifn_serving *);
/* Clear-and-recheck: nonzero means loop must continue pumping immediately. */
int ifn_serving_ack(ifn_serving *);

/* Worker only, serialized on one caller-owned thread. Model/session are borrowed
 * prepared handles, bootstrapped and ultimately closed by that same worker.
 * Session is exclusively loaned until unbind: no other request submitter.
 * Provider/table stay loaded through destruction. No implicit GPU bootstrap. */
ifn_serving_status ifn_serving_worker_bind(ifn_serving *, const ifn_infer_api_v1 *,
                                           ifn_infer_model *, ifn_infer_session *);
/* OK reports completed lifecycle work; inspect each job result for success.
 * Throughput drives a cohort through the public incremental lifecycle.
 * Individual members can complete/retire while the sole worker advances peers.
 * Opt-in refill accepts loop-dispatched jobs at synchronized provider boundaries.
 * A new shared owner waits until previous provider cleanup succeeds. */
ifn_serving_status ifn_serving_worker_step(ifn_serving *);
/* Failed close retains slot/handle; another step retries close only. Poisoned
 * workers never dispatch new jobs. Caller supplies bounded recovery/supervision. */
ifn_serving_status ifn_serving_worker_unbind(ifn_serving *);
#ifdef __cplusplus
}
#endif
#endif
